# Module 06 — Document Loading and Text Splitting
# =================================================
# Concept  : Preparing raw documents for indexing in a RAG pipeline.
# Covers   : Document object, TextLoader, RecursiveCharacterTextSplitter,
#            chunk size tradeoffs, metadata propagation
# Run      : python 06_document_loading.py
# Requires : No API key needed for this module
#
# Verified against langchain-community==0.3.7, langchain-text-splitters==0.3.2

import os
import tempfile
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SAMPLE_TEXT = """
Introduction to Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) improves language model outputs by grounding
them in retrieved external documents. Instead of relying solely on parametric
knowledge baked into model weights, a RAG system retrieves relevant passages from
a knowledge base at inference time and passes them as context to the generator.

Architecture

A RAG pipeline has two phases. The indexing phase runs offline: documents are loaded,
split into chunks, converted to embedding vectors, and stored in a vector database.
The query phase runs online for each user request: the query is embedded, the top-k
similar chunks are retrieved, and the chunks plus query are sent to the LLM.

Chunking Strategy

Chunk size directly affects retrieval quality. Smaller chunks (128-256 tokens) improve
precision: each chunk covers one idea, so a retrieved chunk is almost certainly relevant.
Larger chunks (512-1024 tokens) improve recall: they preserve more context around the
answer, which helps the LLM reason over longer passages.

The overlap parameter controls how many characters are shared between adjacent chunks.
Overlap prevents answers near a boundary from being split across two separate chunks.
A good default is 10-15 percent of chunk size.

Evaluation

RAG pipelines are evaluated on four metrics. Faithfulness measures whether the answer
is supported by the retrieved context. Answer relevance measures whether the answer
addresses the question. Context recall measures whether the retrieved chunks contain all
needed information. Context precision measures whether every retrieved chunk was
necessary, penalizing irrelevant retrievals.
"""


# --- 1. The Document object --------------------------------------------------
#
# Document is the core data structure throughout LangChain's document layer.
# page_content holds the text. metadata is a dict that travels with the
# document through splitting, embedding, and retrieval.
# Always store the source in metadata so users can see where answers came from.

print("1. Document object")

doc = Document(
    page_content="FAISS is a library for efficient similarity search of dense vectors.",
    metadata={"source": "glossary.txt", "page": 1},
)
print("content :", doc.page_content)
print("metadata:", doc.metadata)
print()


# --- 2. TextLoader -----------------------------------------------------------
#
# Reads a plain text file and returns [Document].
# One Document per file by default, with the file path in metadata["source"].
# For PDFs: PyPDFLoader. For web pages: WebBaseLoader.
# All loaders return the same Document type, so the rest of the pipeline
# is loader-agnostic.

print("2. TextLoader")

with tempfile.NamedTemporaryFile(
    mode="w", suffix=".txt", delete=False, encoding="utf-8"
) as f:
    f.write(SAMPLE_TEXT)
    tmp_path = f.name

loader = TextLoader(tmp_path, encoding="utf-8")
docs = loader.load()

print(f"documents: {len(docs)}")
print(f"length   : {len(docs[0].page_content)} chars")
print(f"source   : {docs[0].metadata['source']}")
print()


# --- 3. RecursiveCharacterTextSplitter ---------------------------------------
#
# The recommended splitter for most use cases.
# It tries each separator in order, moving to the next only if the chunk
# is still too large:
#   1. paragraph boundary (\n\n)
#   2. sentence boundary (\n)
#   3. word boundary (" ")
#   4. character ("")
#
# This produces semantically coherent chunks rather than arbitrary cuts.
#
# add_start_index=True adds a "start_index" key to each chunk's metadata,
# which tells you where in the original document the chunk begins.
# Critical for debugging failed retrievals.

print("3. RecursiveCharacterTextSplitter")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80,
    length_function=len,
    add_start_index=True,
)

chunks = splitter.split_documents(docs)
avg_len = sum(len(c.page_content) for c in chunks) // len(chunks)
print(f"input : {len(docs[0].page_content)} chars")
print(f"output: {len(chunks)} chunks, avg {avg_len} chars/chunk")
print()

for i, chunk in enumerate(chunks[:3]):
    print(f"chunk {i+1}  ({len(chunk.page_content)} chars, "
          f"start={chunk.metadata.get('start_index')}):")
    print(chunk.page_content[:200].strip())
    print()


# --- 4. Chunk size tradeoffs -------------------------------------------------
#
# There is no universally correct chunk size.
# Small chunks  -> higher precision, lower recall, more to embed
# Large chunks  -> lower precision, higher recall, fewer to embed
#
# Practical approach: start with 400-600 chars, evaluate with RAGAS,
# then tune based on context precision and context recall scores.

print("4. Chunk size comparison")

for size in [200, 500, 1000]:
    sp = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=size // 10)
    c = sp.split_documents(docs)
    avg = sum(len(x.page_content) for x in c) // len(c)
    print(f"  chunk_size={size:4d}: {len(c):2d} chunks, avg {avg} chars/chunk")

os.unlink(tmp_path)
