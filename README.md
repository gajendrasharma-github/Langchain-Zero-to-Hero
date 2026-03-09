# LangChain: From Zero to Hero

A structured, code-first guide to building LLM applications with LangChain 0.3.x.

Ten modules. Each covers one concept. Each builds on the previous one. By module 09 you
have a working RAG pipeline and a tool-calling agent. Module 10 evaluates the pipeline
with RAGAS.

Tested on Python 3.10, 3.11, 3.12.

---

## Setup

```bash
git clone https://github.com/gajendrasharma-github/langchain-zero-to-hero
cd langchain-zero-to-hero
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and set your API key (see "Switching providers" below)
```

Run any module directly:

```bash
python 01_llm_basics.py
python 08_rag_pipeline.py
python 10_evaluation.py
```

Generate architecture diagrams (no API key needed):

```bash
python diagrams/generate.py
# writes diagrams/lcel_chain.png and diagrams/rag_pipeline.png
```

---

## Switching providers

All provider configuration lives in **one file: `llm_provider.py`**.
No other file needs to change when you switch.

### Using OpenAI (default)

`llm_provider.py` is already configured for OpenAI. Set your key in `.env`:

```
OPENAI_API_KEY=sk-...
```

### Using Google Gemini

1. Install the Gemini package:

```bash
pip install langchain-google-genai==2.0.7
```

2. In `llm_provider.py`, comment out the OpenAI block and uncomment the Gemini block:

```python
# ── A. OpenAI (default) — comment this out ───────────────────────────────────
# from langchain_openai import ChatOpenAI as _ChatModel
# from langchain_openai import OpenAIEmbeddings as _EmbeddingModel
# _LLM_MODEL      = "gpt-4o-mini"
# ...

# ── B. Google Gemini — uncomment this ────────────────────────────────────────
from langchain_google_genai import ChatGoogleGenerativeAI as _ChatModel
from langchain_google_genai import GoogleGenerativeAIEmbeddings as _EmbeddingModel
_LLM_MODEL      = "gemini-1.5-flash"
_EMBED_MODEL    = "models/text-embedding-004"
_MAX_TOKENS_KEY = "max_output_tokens"
_JSON_BIND_ARGS = {"response_mime_type": "application/json"}
```

3. Set your key in `.env`:

```
GOOGLE_API_KEY=your-google-api-key
```

That's all. Every module now runs with Gemini.

---

## Modules

| # | File | What it teaches |
|---|------|----------------|
| 01 | `01_llm_basics.py` | LLM wrapper — invoke, stream, batch, async, JSON mode |
| 02 | `02_prompt_templates.py` | ChatPromptTemplate, MessagesPlaceholder, few-shot, partial |
| 03 | `03_lcel_chains.py` | LCEL pipe, RunnablePassthrough, RunnableParallel, branching, fallbacks |
| 04 | `04_output_parsers.py` | StrOutputParser, JsonOutputParser, PydanticOutputParser |
| 05 | `05_memory_and_chat.py` | InMemoryChatMessageHistory, RunnableWithMessageHistory, trim_messages, file persistence |
| 06 | `06_document_loading.py` | TextLoader, RecursiveCharacterTextSplitter, chunk strategy |
| 07 | `07_embeddings_vectorstores.py` | Embeddings, FAISS, MMR, as_retriever, save/load |
| 08 | `08_rag_pipeline.py` | Full RAG: load, split, embed, retrieve, generate, async, persistence |
| 09 | `09_agents_and_tools.py` | @tool, safe math eval, FAISS-backed search, bind_tools, tool loop |
| 10 | `10_evaluation.py` | RAGAS: faithfulness, answer_relevancy, context_recall, context_precision |

---

## The core idea

LangChain Expression Language (LCEL) composes processing steps with Python's `|` operator.
Every step that implements `.invoke()` is a Runnable and chains with anything else:

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from llm_provider import get_llm

chain = (
    ChatPromptTemplate.from_template("Explain {concept} in one sentence.")
    | get_llm()
    | StrOutputParser()
)

print(chain.invoke({"concept": "vector embeddings"}))
```

A chain defined this way automatically supports `.invoke()`, `.stream()`, `.batch()`,
and `.ainvoke()` — no extra code needed for any of those modes.

The full RAG pipeline this course builds toward:

![RAG pipeline](diagrams/rag_pipeline.png)

---

## Prerequisites

- Python 3.10+
- An API key for your chosen provider
- Basic Python: functions, classes, list comprehensions, async/await

---

## Pinned versions

```
langchain==0.3.7
langchain-core==0.3.21
langchain-community==0.3.7
langchain-text-splitters==0.3.2
langchain-openai==0.2.9        # OpenAI provider
# langchain-google-genai==2.0.7  # Gemini provider (optional)
faiss-cpu==1.9.0
openai==1.57.0
ragas==0.1.21
datasets==2.21.0
```

See `requirements.txt` for the full list.
