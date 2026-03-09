# Module 07 — Embeddings and Vector Stores
# ==========================================
# Concept  : Converting text to vectors and searching by semantic similarity.
# Covers   : Embeddings, FAISS.from_texts, similarity_search,
#            similarity_search_with_score, MMR, as_retriever, save/load
# Run      : python 07_embeddings_vectorstores.py
# Requires : API key in .env  (see .env.example)
#
# Provider : controlled entirely by llm_provider.py.
#            Switching providers also switches the embedding model.
#
# Verified against faiss-cpu==1.9.0, langchain-community==0.3.7

import tempfile
from langchain_community.vectorstores import FAISS
from llm_provider import get_embeddings

embeddings = get_embeddings()


# --- 1. Embeddings -----------------------------------------------------------
#
# An embedding is a dense vector that encodes semantic meaning.
# Two texts with similar meaning have vectors that point in similar directions.
# This is what allows semantic search: "king - man + woman" is a famous
# example of vector arithmetic producing meaningful results.
#
# Provider defaults:
#   OpenAI  — text-embedding-3-small  (1536 dims)
#   Gemini  — text-embedding-004      (768 dims)
#
# Start with the default. Upgrade only if retrieval quality is insufficient.

print("1. Embeddings")

vector = embeddings.embed_query("What is a vector database?")
print(f"dimensions : {len(vector)}")
print(f"first 5    : {[round(v, 4) for v in vector[:5]]}")
print()

texts = [
    "FAISS is a library for fast vector similarity search.",
    "ChromaDB is an open-source embedding database.",
    "Pinecone is a managed vector database service.",
]
doc_vectors = embeddings.embed_documents(texts)
print(f"embedded {len(doc_vectors)} documents, {len(doc_vectors[0])} dims each")
print()


# --- 2. FAISS index ----------------------------------------------------------
#
# FAISS is the standard in-memory vector store for development and
# small-to-medium production workloads.
# For corpora above ~10 million vectors, consider a managed service
# (Pinecone, Weaviate) or switch to an IVF-indexed FAISS.
#
# from_texts() embeds and indexes in one call.

print("2. Building a FAISS index")

knowledge_base = [
    "RAG stands for Retrieval-Augmented Generation. It grounds LLM output in retrieved facts.",
    "FAISS supports flat (exact) and IVF (approximate) indexes. Flat is exact but O(n) at query time.",
    "LangChain uses the Runnable interface. Any step implementing invoke() composes with |.",
    "Embeddings convert text into dense vectors. Similar meaning produces similar vector direction.",
    "Chunk size in a RAG pipeline controls the precision-recall tradeoff in retrieval.",
    "RAGAS measures RAG quality: faithfulness, answer relevance, context precision, context recall.",
    "LangGraph extends LangChain with stateful, cyclic graphs for multi-agent workflows.",
    "Fine-tuning updates model weights on task-specific data. RAG does not update weights.",
    "Vector similarity search finds the k nearest neighbors by cosine or L2 distance.",
    "The lost-in-the-middle problem: LLMs attend more to context at the start and end of a window.",
]

vs = FAISS.from_texts(texts=knowledge_base, embedding=embeddings)
print(f"indexed {vs.index.ntotal} vectors")
print()


# --- 3. similarity_search ----------------------------------------------------
#
# Embeds the query and returns the k most similar Documents.
# Pipeline: query string -> embed -> nearest-neighbor search -> Documents

print("3. similarity_search")

results = vs.similarity_search("How does RAG differ from fine-tuning?", k=3)
for i, doc in enumerate(results):
    print(f"  [{i+1}] {doc.page_content}")
print()


# --- 4. similarity_search_with_score ----------------------------------------
#
# Returns (Document, float) pairs. Score is the L2 distance in FAISS
# (lower = more similar). Use scores to apply a relevance threshold and
# discard results above the cutoff to avoid injecting noise into the prompt.

print("4. similarity_search_with_score")

scored = vs.similarity_search_with_score("What evaluation metrics exist for RAG?", k=4)
for doc, score in scored:
    print(f"  score={score:.4f} | {doc.page_content[:80]}")
print()


# --- 5. Maximal Marginal Relevance -------------------------------------------
#
# Standard similarity search can return redundant results. If the top-3
# chunks all express the same idea, you're wasting context window space.
# MMR penalizes candidates that are too similar to already-selected results,
# balancing relevance against diversity.
#
# fetch_k: candidates to retrieve first (should be > k)
# lambda_mult: 0.0 = full diversity, 1.0 = full relevance

print("5. Maximal Marginal Relevance (MMR)")

mmr = vs.max_marginal_relevance_search(
    "Tell me about vector search and LLM evaluation",
    k=4,
    fetch_k=10,
    lambda_mult=0.5,
)
for doc in mmr:
    print(f"  {doc.page_content[:90]}")
print()


# --- 6. as_retriever ---------------------------------------------------------
#
# Converts the FAISS store into a Runnable that accepts a query string
# and returns List[Document]. This is how the vector store plugs into
# an LCEL chain — it becomes one more composable step.

print("6. as_retriever()")

retriever = vs.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3, "fetch_k": 8, "lambda_mult": 0.5},
)

docs = retriever.invoke("What is the difference between FAISS and Pinecone?")
print(f"retrieved {len(docs)} documents")
for doc in docs:
    print(f"  {doc.page_content[:90]}")
print()


# --- 7. Save and load --------------------------------------------------------
#
# Always persist your index to disk. Embedding a large corpus costs money
# and takes time — you do not want to redo it on every restart.
#
# allow_dangerous_deserialization=True is required in langchain-community 0.3.x
# because FAISS uses pickle internally. Only load indexes you created yourself.

print("7. Persist and reload")

with tempfile.TemporaryDirectory() as tmpdir:
    vs.save_local(tmpdir)
    print(f"saved to {tmpdir}")

    reloaded = FAISS.load_local(
        tmpdir,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print(f"reloaded: {reloaded.index.ntotal} vectors")
    r = reloaded.similarity_search("What is MMR?", k=1)
    print(f"query on reloaded index: {r[0].page_content[:80]}")
    print()

# Self-check
assert vs.index.ntotal == len(knowledge_base)
assert len(results) == 3
assert len(scored) == 4
print("All assertions passed.")
