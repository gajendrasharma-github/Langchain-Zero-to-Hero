# Module 01 — LLM Basics
# =======================
# Concept  : The core LLM wrapper.
# Covers   : invoke, stream, batch, async, response metadata, bind
# Run      : python 01_llm_basics.py
# Requires : API key in .env  (see .env.example)
#
# Provider : controlled entirely by llm_provider.py.
#            To switch from OpenAI to Gemini, edit that one file and update .env.
#
# Verified against langchain-openai==0.2.9 / langchain-google-genai==2.0.7

import asyncio
from langchain_core.messages import HumanMessage, SystemMessage
from llm_provider import get_llm, get_json_llm

# temperature=0 makes responses deterministic — useful during development.
# max_tokens caps response length. get_llm() translates this to the
# provider-specific kwarg (e.g. max_output_tokens for Gemini).

llm = get_llm(temperature=0, max_tokens=512)


# --- 1. invoke() -------------------------------------------------------------
#
# The simplest call. Accepts a string or a list of typed message objects.
# Returns an AIMessage. The text is in response.content.
#
# SystemMessage sets context without appearing as a user turn.
# HumanMessage is the user's input.
# Passing a plain string is shorthand for [HumanMessage(content=string)].

print("1. invoke()")

response = llm.invoke([
    SystemMessage(content="You are a concise technical assistant. Keep answers under 50 words."),
    HumanMessage(content="What is a vector database?"),
])

print(response.content)
print("tokens used:", response.usage_metadata)
print()


# --- 2. stream() -------------------------------------------------------------
#
# Yields AIMessageChunk objects as tokens arrive from the API.
# Use whenever the user should see output incrementally.
# The interface is otherwise identical to invoke() — just iterate.

print("2. stream()")

for chunk in llm.stream("Name three Python libraries used in LLM applications. Be brief."):
    print(chunk.content, end="", flush=True)

print("\n")


# --- 3. batch() --------------------------------------------------------------
#
# Processes a list of inputs and returns a list of responses in the same order.
# LangChain handles concurrency internally.
# Faster than calling invoke() in a loop for multiple independent inputs.

print("3. batch()")

questions = [
    "What is LangChain in one sentence?",
    "What is FAISS in one sentence?",
    "What is RAGAS in one sentence?",
]

responses = llm.batch(questions)

for q, r in zip(questions, responses):
    print(f"Q: {q}")
    print(f"A: {r.content}\n")


# --- 4. ainvoke() ------------------------------------------------------------
#
# All Runnables have async versions: ainvoke(), astream(), abatch().
# Use these in FastAPI handlers or any async context.
# The sync methods block; the async ones do not.

async def async_example():
    print("4. ainvoke()")
    r = await llm.ainvoke(
        "In one sentence: what problem does retrieval-augmented generation solve?"
    )
    print(r.content)
    print()

asyncio.run(async_example())


# --- 5. get_json_llm() -------------------------------------------------------
#
# Returns an LLM pre-configured to emit JSON output.
# get_json_llm() wraps the provider-specific JSON-mode binding so this code
# works unchanged when you switch providers in llm_provider.py.
#
# (Under the hood: response_format={"type":"json_object"} for OpenAI,
#  response_mime_type="application/json" for Gemini — all hidden in provider.py)

print("5. JSON output via get_json_llm()")

json_llm = get_json_llm(llm)   # reuses the existing llm instance
result = json_llm.invoke(
    'Return a JSON object with keys "name" and "primary_use" for LangChain.'
)
print(result.content)
print()

# Self-check
assert isinstance(result.content, str) and len(result.content) > 0
print("All assertions passed.")

# Production note: the LLM instance is thread-safe. Instantiate once at module
# level, not inside request handlers. Each call creates a new HTTP request.
