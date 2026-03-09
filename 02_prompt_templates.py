# Module 02 — Prompt Templates
# ==============================
# Concept  : Structuring and reusing prompts.
# Covers   : ChatPromptTemplate, MessagesPlaceholder,
#            FewShotChatMessagePromptTemplate, partial()
# Run      : python 02_prompt_templates.py
# Requires : API key in .env  (see .env.example)
#
# Provider : controlled entirely by llm_provider.py.
#
# Verified against langchain-core==0.3.21

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    FewShotChatMessagePromptTemplate,
)
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from llm_provider import get_llm

llm    = get_llm()
parser = StrOutputParser()


# --- 1. ChatPromptTemplate ---------------------------------------------------
#
# Builds a list of typed messages from (role, content) tuples.
# Variables in {curly_braces} become required keys in invoke().
# Roles: "system", "human", "ai"
#
# The key reason to use templates instead of f-strings: templates are
# Runnables. They compose with | and support all execution modes.

print("1. ChatPromptTemplate")

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in {domain}. Answer in under 40 words."),
    ("human", "{question}"),
])

# Inspect the formatted messages before calling the LLM.
# This is useful for debugging — you see exactly what the model receives.
messages = prompt.format_messages(
    domain="distributed systems",
    question="What is eventual consistency?"
)
for m in messages:
    print(f"[{m.type}] {m.content}")
print()

chain = prompt | llm | parser
print(chain.invoke({"domain": "machine learning", "question": "What is overfitting?"}))
print()


# --- 2. MessagesPlaceholder --------------------------------------------------
#
# Inserts a list of messages at a specific position in the prompt.
# This is the standard way to inject conversation history.
# The variable name in the placeholder must match the key passed to invoke().

print("2. MessagesPlaceholder")

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Be concise."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

history = [
    HumanMessage(content="My name is Gajendra."),
    AIMessage(content="Hi Gajendra, how can I help you today?"),
]

chain = chat_prompt | llm | parser
print(chain.invoke({"history": history, "input": "What is my name?"}))
print()


# --- 3. Few-shot prompting ---------------------------------------------------
#
# Giving the LLM examples of the task before the real query is one of
# the most reliable ways to control output format and style.
#
# FewShotChatMessagePromptTemplate wraps a list of examples into typed
# chat messages inserted before the user's real query.

print("3. Few-shot ChatPromptTemplate")

examples = [
    {
        "input": "LangChain",
        "output": "Python framework for composing LLM applications. Core abstraction: Runnables connected with |.",
    },
    {
        "input": "FAISS",
        "output": "Facebook library for fast approximate nearest-neighbor search. Standard vector store for RAG.",
    },
    {
        "input": "RAGAS",
        "output": "Evaluation framework for RAG. Measures faithfulness, context precision, context recall.",
    },
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

few_shot = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

final_prompt = ChatPromptTemplate.from_messages([
    ("system", "You define AI tools in one sentence following the demonstrated pattern."),
    few_shot,
    ("human", "{input}"),
])

chain = final_prompt | llm | parser
print(chain.invoke({"input": "ChromaDB"}))
print(chain.invoke({"input": "LangGraph"}))
print()


# --- 4. partial() ------------------------------------------------------------
#
# Pre-fills some variables at setup time, returning a new template that
# only requires the remaining variables at call time.
# Use when some values are fixed (e.g., domain, language) and others vary
# per request (e.g., the user's question).

print("4. partial()")

base = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in {domain}. Respond in {language}."),
    ("human", "{question}"),
])

specialized = base.partial(domain="retrieval-augmented generation", language="English")

chain = specialized | llm | parser
result = chain.invoke({"question": "What is the difference between dense and sparse retrieval?"})
print(result)

# Self-check
assert isinstance(result, str) and len(result) > 0
print("\nAll assertions passed.")
