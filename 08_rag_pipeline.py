# Module 08 — Complete RAG Pipeline
# ====================================
# Concept  : End-to-end RAG: load -> split -> embed -> retrieve -> generate.
# Covers   : Full LCEL RAG chain, format_docs helper, source attribution,
#            RunnableParallel for answer + sources, async RAG, FAISS persistence
# Run      : python 08_rag_pipeline.py
# Requires : API key in .env  (see .env.example)
#
# Provider : controlled entirely by llm_provider.py.
#            Switching providers also switches the embedding model.
#
# This module assembles modules 06 and 07 into one working system.
# Each individual step was covered in isolation; here they compose.
#
# Verified against langchain==0.3.7, faiss-cpu==1.9.0

import asyncio
import os
import tempfile
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from llm_provider import get_llm, get_embeddings

KNOWLEDGE_BASE = """
The Transformer Architecture

The transformer, introduced in "Attention Is All You Need" (Vaswani et al., 2017),
replaced recurrent networks for sequence modeling. Its core innovation is self-attention:
every token attends directly to every other token in the sequence, regardless of distance.
This eliminates the vanishing gradient problem that plagued RNNs and enables full
parallelization during training.

Self-Attention

Self-attention computes three projections from the input: Query (Q), Key (K), Value (V).
The attention score between two tokens is the dot product of Q and K, scaled by sqrt(d_k),
then softmax-normalized. The output is the weighted sum of V vectors. Multi-head attention
runs this process in parallel with multiple projection sets, letting the model attend to
different types of relationships simultaneously.

Positional Encoding

Transformers have no built-in notion of sequence order. Positional encodings are added
to input embeddings to inject position information. The original paper used fixed
sinusoidal encodings. Modern models use learned positional embeddings or Rotary Position
Embeddings (RoPE), which generalize better to sequence lengths not seen during training.

Pre-training and Fine-tuning

LLMs are trained in two phases. Pre-training on large corpora via next-token prediction
teaches language patterns and world knowledge. Fine-tuning adapts the model to a specific
task. Instruction tuning — supervised fine-tuning on instruction-response pairs — produces
the helpful behavior of models like GPT-4 and Claude.

Limitations

The context window caps how much text the model processes at once. Hallucination, where
the model generates plausible but factually incorrect text, remains a fundamental challenge.
RAG directly addresses both: retrieval supplies the relevant facts at inference time, and
grounding generation in retrieved context reduces hallucination.
"""

FAISS_INDEX_DIR = "faiss_index"


# --- Step 1: Load ------------------------------------------------------------

print("Step 1: Load")

with tempfile.NamedTemporaryFile(
    mode="w", suffix=".txt", delete=False, encoding="utf-8"
) as f:
    f.write(KNOWLEDGE_BASE)
    tmp_path = f.name

loader  = TextLoader(tmp_path, encoding="utf-8")
raw_docs = loader.load()
print(f"{len(raw_docs)} document, {len(raw_docs[0].page_content)} chars")
print()


# --- Step 2: Split -----------------------------------------------------------

print("Step 2: Split")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100,
    add_start_index=True,
)

chunks = splitter.split_documents(raw_docs)
avg = sum(len(c.page_content) for c in chunks) // len(chunks)
print(f"{len(chunks)} chunks, avg {avg} chars/chunk")
print()


# --- Step 3: Embed and index (with persistence) ------------------------------
#
# We save the FAISS index to disk so:
#   1. You pay the embedding cost once, not on every run.
#   2. Module 09's agent can load the same index without re-embedding.
#
# On subsequent runs the saved index is reloaded instead of re-embedded.

print("Step 3: Embed and index")

embeddings = get_embeddings()

if Path(FAISS_INDEX_DIR).exists():
    print(f"  loading existing index from {FAISS_INDEX_DIR}/")
    vs = FAISS.load_local(
        FAISS_INDEX_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )
else:
    print("  embedding documents and building index...")
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(FAISS_INDEX_DIR)
    print(f"  index saved to {FAISS_INDEX_DIR}/")

print(f"{vs.index.ntotal} vectors indexed")
print()

os.unlink(tmp_path)   # temp text file no longer needed


# --- Step 4: Retriever -------------------------------------------------------
#
# as_retriever() makes the vector store a composable Runnable.
# MMR prevents redundant chunks from filling the context window.
# k=4 is a practical default: enough context without overwhelming the LLM.

print("Step 4: Retriever")

retriever = vs.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
)

test = retriever.invoke("What are the limitations of transformer models?")
print(f"{len(test)} chunks retrieved for test query")
for d in test:
    print(f"  start={d.metadata.get('start_index')}: {d.page_content[:80].strip()}")
print()


# --- Step 5: RAG chain -------------------------------------------------------
#
# Structure:
#   {"context": retriever | format_docs, "question": RunnablePassthrough()}
#   -> RAG_PROMPT -> llm -> parser
#
# The dict step runs two branches in parallel on the same input string:
#   context branch  : embeds the query, retrieves chunks, joins them as text
#   question branch : keeps the original query string for the prompt
#
# format_docs joins Documents into one block of text separated by "---".
# The separator helps the LLM treat them as distinct sources.
#
# The system prompt tells the LLM to stay within the provided context.
# This is the primary defense against hallucination in a RAG system.

print("Step 5: RAG chain")

llm = get_llm()

RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer using only the provided context. "
        "If the answer is not in the context, say 'I don't have enough information.' "
        "Do not use knowledge from outside the context.",
    ),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

def format_docs(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | RAG_PROMPT
    | llm
    | StrOutputParser()
)

questions = [
    "What is self-attention and what does it compute?",
    "How does RAG reduce hallucination?",
    "What is the difference between pre-training and fine-tuning?",
    "What is the current valuation of OpenAI?",  # out-of-context; should refuse
]

for q in questions:
    print(f"Q: {q}")
    print(f"A: {rag_chain.invoke(q)[:280]}")
    print()


# --- Step 6: Source attribution ----------------------------------------------
#
# Production RAG always returns the source chunks alongside the answer.
# Users need to verify claims. Engineers need to debug retrieval failures.
# RunnableParallel runs both branches on the same input simultaneously.

print("Step 6: Source attribution")

rag_with_sources = RunnableParallel(
    answer=rag_chain,
    sources=retriever,
)

result = rag_with_sources.invoke(
    "What problem did transformers solve compared to RNNs?"
)

print(f"Answer:\n{result['answer']}\n")
print("Sources:")
for i, doc in enumerate(result["sources"]):
    print(
        f"  [{i+1}] start={doc.metadata.get('start_index')}, "
        f"{len(doc.page_content)} chars"
    )
    print(f"       {doc.page_content[:100].strip()}...")
print()


# --- Step 7: Async RAG -------------------------------------------------------
#
# In a FastAPI or async web app you should use ainvoke() / astream() so the
# event loop is not blocked while waiting for the LLM response.
# The chain is identical — only the calling convention changes.

print("Step 7: Async RAG")

async def ask_async(question: str) -> str:
    return await rag_chain.ainvoke(question)

async_answer = asyncio.run(
    ask_async("What are positional encodings and why are they needed?")
)
print(f"Q: What are positional encodings and why are they needed?")
print(f"A: {async_answer[:280]}")
print()

# Self-check
assert result["answer"] and len(result["sources"]) > 0
assert async_answer and len(async_answer) > 0
print("All assertions passed.")
