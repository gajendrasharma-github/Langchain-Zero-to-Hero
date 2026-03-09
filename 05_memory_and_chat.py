# Module 05 — Memory and Conversation History
# =============================================
# Concept  : Persisting conversation context across LLM calls.
# Covers   : InMemoryChatMessageHistory, RunnableWithMessageHistory,
#            multi-session management, trim_messages, file-based persistence
# Run      : python 05_memory_and_chat.py
# Requires : API key in .env  (see .env.example)
#
# Provider : controlled entirely by llm_provider.py.
#
# Verified against langchain-core==0.3.21
#
# Import note: InMemoryChatMessageHistory lives in langchain_core.chat_history
# in 0.3.x. The old langchain.memory path is removed.

import json
import os
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, trim_messages
from langchain_core.messages import messages_from_dict, messages_to_dict
from llm_provider import get_llm

llm    = get_llm()
parser = StrOutputParser()

# What memory actually is:
# LLMs are stateless. Every call starts fresh. "Memory" in LangChain is
# injecting past messages into the prompt before each call. There is no
# persistent model state — it is structured prompt management.


# --- 1. InMemoryChatMessageHistory -------------------------------------------
#
# A list of messages with add/get methods. Lives in RAM.
# See section 4 below for a simple file-backed alternative that survives
# process restarts without requiring a database.

print("1. InMemoryChatMessageHistory")

history = InMemoryChatMessageHistory()
history.add_user_message("My name is Gajendra. I work on RAG pipelines.")
history.add_ai_message("Got it, Gajendra. RAG is a great area to specialize in.")

for m in history.messages:
    print(f"  [{m.type}] {m.content[:80]}")
print()


# --- 2. RunnableWithMessageHistory -------------------------------------------
#
# Wraps any chain to automatically:
#   1. Load history for the given session_id before each call
#   2. Append the new human message before calling the chain
#   3. Append the AI response after the call
#
# You provide a factory function (session_id -> history object).
# Different session_ids are completely independent.

print("2. RunnableWithMessageHistory")

session_store: dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Be concise."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

chain = prompt | llm | parser

chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

# session_id goes in config under "configurable"
alice = {"configurable": {"session_id": "alice-001"}}
bob   = {"configurable": {"session_id": "bob-001"}}

# Alice's session
r1 = chain_with_history.invoke({"input": "My name is Alice. I build chatbots."}, config=alice)
print(f"Alice turn 1: {r1}")

r2 = chain_with_history.invoke({"input": "What am I building?"}, config=alice)
print(f"Alice turn 2: {r2}")

# Bob's session — completely separate history
r3 = chain_with_history.invoke({"input": "My name is Bob."}, config=bob)
print(f"Bob   turn 1: {r3}")

r4 = chain_with_history.invoke({"input": "What is my name?"}, config=bob)
print(f"Bob   turn 2: {r4}")
print()


# --- 3. trim_messages --------------------------------------------------------
#
# As a conversation grows, token cost and latency grow too.
# trim_messages() trims the history to stay within a token budget.
#
# strategy="last"    keeps the most recent messages (most common)
# include_system=True always keeps the system message
# start_on="human"   ensures trimming never leaves an orphaned AI message first

print("3. trim_messages")

long_history = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="What is LangChain?"),
    AIMessage(content="LangChain is a framework for building LLM applications."),
    HumanMessage(content="What is LangGraph?"),
    AIMessage(content="LangGraph is an extension for stateful multi-actor workflows."),
    HumanMessage(content="What is FAISS?"),
    AIMessage(content="FAISS is a library for fast vector similarity search."),
    HumanMessage(content="What is RAGAS?"),
    AIMessage(content="RAGAS is a framework for evaluating RAG pipelines."),
]

trimmed = trim_messages(
    long_history,
    max_tokens=200,
    strategy="last",
    token_counter=llm,       # uses the LLM's tokenizer for accurate counting
    include_system=True,
    allow_partial=False,
    start_on="human",
)

print(f"original : {len(long_history)} messages")
print(f"trimmed  : {len(trimmed)} messages")
for m in trimmed:
    print(f"  [{m.type}] {m.content[:60]}")
print()


# --- 4. File-backed persistence ----------------------------------------------
#
# InMemoryChatMessageHistory is lost when the process exits.
# For persistence without a database, serialize to JSON on disk.
# For a real production system, use a database-backed history class from
# langchain_community.chat_message_histories (SQLite, Redis, Postgres, etc.)
#
# This pattern shows the mechanics: serialize with messages_to_dict(),
# reload with messages_from_dict().

print("4. File-backed persistence (JSON)")

HISTORY_FILE = Path("chat_history_demo.json")

def save_history(session_id: str, history: InMemoryChatMessageHistory) -> None:
    data = {}
    if HISTORY_FILE.exists():
        data = json.loads(HISTORY_FILE.read_text())
    data[session_id] = messages_to_dict(history.messages)
    HISTORY_FILE.write_text(json.dumps(data, indent=2))

def load_history(session_id: str) -> InMemoryChatMessageHistory:
    h = InMemoryChatMessageHistory()
    if HISTORY_FILE.exists():
        data = json.loads(HISTORY_FILE.read_text())
        if session_id in data:
            h.add_messages(messages_from_dict(data[session_id]))
    return h

# Simulate saving and reloading a session
demo_hist = InMemoryChatMessageHistory()
demo_hist.add_user_message("Remember: my project is a RAG pipeline for legal documents.")
demo_hist.add_ai_message("Noted. I'll keep the legal RAG context in mind.")

save_history("demo-session", demo_hist)
reloaded = load_history("demo-session")

print(f"saved {len(demo_hist.messages)} messages, reloaded {len(reloaded.messages)}")
for m in reloaded.messages:
    print(f"  [{m.type}] {m.content[:70]}")

# Clean up demo file
HISTORY_FILE.unlink(missing_ok=True)
print()


# --- 5. Sessions summary -----------------------------------------------------

print("5. Sessions stored in memory this run")
for sid, hist in session_store.items():
    print(f"  {sid}: {len(hist.messages)} messages")

# Self-check
assert len(session_store) == 2
assert "alice-001" in session_store and "bob-001" in session_store
print("\nAll assertions passed.")
