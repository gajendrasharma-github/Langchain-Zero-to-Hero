# Module 03 — LangChain Expression Language (LCEL)
# ==================================================
# Concept  : Composing Runnables into chains with the | operator.
# Covers   : RunnablePassthrough, RunnableParallel, RunnableLambda,
#            branching, .with_fallbacks()
# Run      : python 03_lcel_chains.py
# Requires : API key in .env  (see .env.example)
#
# Provider : controlled entirely by llm_provider.py.
#
# Verified against langchain-core==0.3.21

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel,
    RunnableLambda,
)
from llm_provider import get_llm

llm    = get_llm()
parser = StrOutputParser()


# --- 1. The pipe operator ----------------------------------------------------
#
# | creates a RunnableSequence. Output of each step is the input of the next.
# Every step must be a Runnable: prompts, LLMs, parsers, and anything
# wrapped with RunnableLambda all qualify.
#
# A chain defined this way supports all four execution modes with no extra code:
#   chain.invoke(x)         single result, blocks
#   chain.stream(x)         iterator of chunks
#   chain.batch([x, y, z])  list of results, concurrent
#   await chain.ainvoke(x)  async, single result

print("1. Basic chain with |")

chain = (
    ChatPromptTemplate.from_template("What is {concept}? One sentence.")
    | llm
    | parser
)

print(chain.invoke({"concept": "cosine similarity"}))
print()


# --- 2. RunnablePassthrough --------------------------------------------------
#
# Passes its input to the output unchanged.
# Used to keep the original input available while other branches process it.
#
# The canonical RAG pattern:
#   {"context": retriever | format_docs, "question": RunnablePassthrough()}
#
# This sends the query to the retriever AND preserves the original query
# string for the prompt, both in one step.

print("2. RunnablePassthrough")

chain = RunnableParallel({
    "original":   RunnablePassthrough(),
    "uppercased": RunnableLambda(lambda x: x.upper()),
})

result = chain.invoke("retrieval-augmented generation")
print("original  :", result["original"])
print("uppercased:", result["uppercased"])
print()


# --- 3. RunnableParallel -----------------------------------------------------
#
# Runs multiple chains on the same input concurrently.
# Returns a dict with one key per branch.
# Use for multi-aspect analysis: run several prompts on one piece of text.

print("3. RunnableParallel")

summary_prompt = ChatPromptTemplate.from_template(
    "Summarize this concept in 10 words: {topic}"
)
usecase_prompt = ChatPromptTemplate.from_template(
    "Give one concrete use case for: {topic}"
)

parallel = RunnableParallel({
    "summary":  summary_prompt | llm | parser,
    "use_case": usecase_prompt | llm | parser,
})

result = parallel.invoke({"topic": "vector databases"})
print("summary  :", result["summary"])
print("use_case :", result["use_case"])
print()


# --- 4. RunnableLambda -------------------------------------------------------
#
# Wraps any Python function into a Runnable.
# Use for preprocessing, postprocessing, or business logic inside a chain.

print("4. RunnableLambda")

def format_docs(docs) -> str:
    """Standard helper: joins retrieved Document objects into one context string.
    Used in module 08's RAG chain."""
    return "\n\n".join(doc.page_content for doc in docs)

def add_citation(text: str) -> str:
    return f"{text}\n\nSource: internal knowledge base"

chain = (
    ChatPromptTemplate.from_template("Explain: {text}")
    | llm
    | parser
    | RunnableLambda(add_citation)
)

print(chain.invoke({"text": "semantic search"}))
print()


# --- 5. Branching ------------------------------------------------------------
#
# Route to different sub-chains based on input content.
# A plain function wrapped with RunnableLambda returns whichever
# sub-chain should handle this input. The returned chain is then invoked.

print("5. Branching")

technical_prompt = ChatPromptTemplate.from_template(
    "Give a precise technical answer: {question}"
)
simple_prompt = ChatPromptTemplate.from_template(
    "Explain for a non-technical audience: {question}"
)

def route(input_dict: dict):
    if input_dict.get("audience") == "technical":
        return technical_prompt | llm | parser
    return simple_prompt | llm | parser

branched = RunnableLambda(route)

q = "How does FAISS index vectors?"
print("technical:", branched.invoke({"question": q, "audience": "technical"})[:120])
print("simple:   ", branched.invoke({"question": q, "audience": "general"})[:120])
print()


# --- 6. with_fallbacks() -----------------------------------------------------
#
# Defines a backup chain that runs if the primary raises an exception.
# Essential for production: API outages should not crash your application.

print("6. with_fallbacks()")

def strict_handler(x: str) -> str:
    if not x.strip():
        raise ValueError("empty input")
    return f"processed: {x}"

def safe_handler(x: str) -> str:
    return "fallback: input was empty or invalid"

robust = RunnableLambda(strict_handler).with_fallbacks(
    [RunnableLambda(safe_handler)]
)

r1 = robust.invoke("hello world")
r2 = robust.invoke("")
print(r1)
print(r2)

# Self-check
assert r1.startswith("processed:")
assert r2.startswith("fallback:")
print("\nAll assertions passed.")
