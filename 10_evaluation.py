# Module 10 — RAG Evaluation with RAGAS
# =======================================
# Concept  : Measuring RAG pipeline quality automatically.
# Covers   : RAGAS metrics (faithfulness, answer_relevancy, context_recall,
#            context_precision), building an eval dataset, reading scores
# Run      : python 10_evaluation.py
# Requires : API key in .env  (see .env.example)
#            pip install ragas==0.1.21 datasets==2.21.0
#
# Provider : RAGAS uses a LangChain LLM internally for its LLM-based metrics.
#            We configure it to use the same provider as the rest of the course.
#
# Why evaluate?
# A RAG pipeline can look functional while silently degrading.
# RAGAS gives you four orthogonal signals:
#
#   faithfulness        — is the answer supported by the retrieved context?
#                         Catches hallucination. Target: > 0.8
#   answer_relevancy    — does the answer address the question?
#                         Catches vague or off-topic answers. Target: > 0.8
#   context_recall      — did we retrieve all the information needed?
#                         Catches retriever misses. Target: > 0.7
#   context_precision   — were all retrieved chunks necessary?
#                         Catches noisy retrieval. Target: > 0.7
#
# All scores are 0.0 – 1.0. Higher is better.

from pathlib import Path
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from llm_provider import get_llm, get_embeddings


# ── Setup: LLM and embeddings ─────────────────────────────────────────────────

llm        = get_llm()
embeddings = get_embeddings()

# RAGAS needs to be told which LLM and embedding model to use for its own
# internal scoring steps. We wrap the same provider objects so RAGAS uses
# the same API key and model that the rest of the course uses.
ragas_llm        = LangchainLLMWrapper(llm)
ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

for metric in [faithfulness, answer_relevancy, context_recall, context_precision]:
    metric.llm        = ragas_llm
    metric.embeddings = ragas_embeddings


# ── Build a small RAG pipeline to generate answers ───────────────────────────

FAISS_DIR = "faiss_index"

if Path(FAISS_DIR).exists():
    vs = FAISS.load_local(FAISS_DIR, embeddings, allow_dangerous_deserialization=True)
else:
    # Fallback: embed the same knowledge base as module 08
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    KNOWLEDGE_BASE = """
The Transformer Architecture
The transformer, introduced in "Attention Is All You Need" (Vaswani et al., 2017),
replaced recurrent networks for sequence modeling. Its core innovation is self-attention:
every token attends directly to every other token in the sequence, regardless of distance.

Self-Attention
Self-attention computes Query (Q), Key (K), Value (V) projections. The attention score
between two tokens is dot(Q, K) / sqrt(d_k), softmax-normalized. Output is the weighted
sum of V vectors. Multi-head attention runs this in parallel with multiple projection sets.

Positional Encoding
Transformers have no built-in sequence order. Positional encodings inject position
information into input embeddings. The original paper used sinusoidal encodings.
Modern models use learned or Rotary Position Embeddings (RoPE).

Pre-training and Fine-tuning
LLMs are pre-trained on large corpora via next-token prediction, then fine-tuned
on instruction-response pairs (instruction tuning) to produce helpful behavior.

Limitations
The context window caps how much text the model can process. Hallucination — generating
plausible but incorrect text — remains a fundamental challenge. RAG addresses both by
supplying retrieved facts at inference time and grounding generation in context.
"""
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60)
    from langchain_core.documents import Document as D
    docs = [D(page_content=KNOWLEDGE_BASE)]
    chunks = splitter.split_documents(docs)
    vs = FAISS.from_documents(chunks, embeddings)

retriever = vs.as_retriever(search_type="mmr", search_kwargs={"k": 3, "fetch_k": 8})

RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer using only the provided context. "
        "If the answer is not in the context, say 'I don't have enough information.'",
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


# ── Evaluation dataset ────────────────────────────────────────────────────────
#
# RAGAS requires a dataset with four columns:
#   question      — the query
#   answer        — the RAG pipeline's answer
#   contexts      — list of retrieved chunk strings (not Documents)
#   ground_truth  — a reference answer for recall and precision scoring
#
# In production you build this dataset from real user queries.
# Here we use a small hand-crafted set that covers the knowledge base.

EVAL_QUESTIONS = [
    {
        "question":     "What is self-attention and what does it compute?",
        "ground_truth": "Self-attention computes Query, Key, and Value projections from the input. "
                        "It scores token pairs with dot(Q, K)/sqrt(d_k), applies softmax, "
                        "and returns the weighted sum of V vectors.",
    },
    {
        "question":     "What is the difference between pre-training and fine-tuning?",
        "ground_truth": "Pre-training trains on large corpora via next-token prediction to learn "
                        "language and world knowledge. Fine-tuning adapts the pre-trained model to "
                        "a specific task using a smaller, task-specific dataset.",
    },
    {
        "question":     "How does RAG reduce hallucination?",
        "ground_truth": "RAG retrieves relevant facts from a knowledge base at inference time and "
                        "injects them into the prompt as context, grounding the LLM's generation "
                        "in verified information rather than parametric memory.",
    },
    {
        "question":     "What are positional encodings and why are they needed?",
        "ground_truth": "Positional encodings inject sequence order information into the input "
                        "embeddings. They are needed because the transformer has no built-in notion "
                        "of token position.",
    },
]

print("Building evaluation dataset...")
print("(This calls the RAG pipeline and the LLM for each question — expect API calls)\n")

rows: list[dict] = []
for item in EVAL_QUESTIONS:
    q  = item["question"]
    gt = item["ground_truth"]

    # Generate answer from the RAG pipeline
    answer = rag_chain.invoke(q)

    # Retrieve context chunks (as strings, which RAGAS expects)
    context_docs = retriever.invoke(q)
    contexts     = [doc.page_content for doc in context_docs]

    rows.append({
        "question":     q,
        "answer":       answer,
        "contexts":     contexts,
        "ground_truth": gt,
    })

    print(f"Q: {q}")
    print(f"A: {answer[:200]}")
    print(f"   ({len(contexts)} chunks retrieved)")
    print()

eval_dataset = Dataset.from_list(rows)


# ── Run RAGAS ─────────────────────────────────────────────────────────────────

print("Running RAGAS evaluation...")
print("(Each metric makes additional LLM calls — this may take a minute)\n")

results = evaluate(
    dataset=eval_dataset,
    metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
)

print("\n── RAGAS Scores ─────────────────────────────────────────────────────────")
score_map = results.to_pandas()[
    ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]
].mean()

for metric, score in score_map.items():
    bar   = "█" * int(score * 20)
    color = "GOOD" if score >= 0.7 else "NEEDS WORK"
    print(f"  {metric:<22} {score:.3f}  [{bar:<20}]  {color}")

print()
print("Interpretation:")
print("  faithfulness      > 0.8  → answers stay within the retrieved context")
print("  answer_relevancy  > 0.8  → answers address the question directly")
print("  context_recall    > 0.7  → retriever finds all needed information")
print("  context_precision > 0.7  → retriever avoids injecting noise")
print()
print("To improve scores:")
print("  faithfulness ↓   → tighten the system prompt; use PydanticOutputParser")
print("  answer_relevancy ↓ → improve prompt clarity or increase chunk size")
print("  context_recall ↓   → increase k, decrease chunk size, or try HyDE")
print("  context_precision ↓ → decrease k, increase chunk size, use MMR")
