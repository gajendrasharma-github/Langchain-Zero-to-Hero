# llm_provider.py — Provider Configuration
# ==========================================
# Single file that controls which LLM provider the entire course uses.
#
# HOW TO SWITCH PROVIDERS
# -----------------------
# 1. Comment out the active provider block below.
# 2. Uncomment the provider block you want.
# 3. Set the corresponding API key in your .env file.
# That is all. Every other module imports from here and needs no changes.
#
# Supported providers
#   A. OpenAI       — OPENAI_API_KEY
#   B. Google Gemini — GOOGLE_API_KEY
#
# Install the extra package when switching:
#   pip install langchain-google-genai   (for Gemini)

from dotenv import load_dotenv
load_dotenv()


# ── A. OpenAI (default) ──────────────────────────────────────────────────────
from langchain_openai import ChatOpenAI as _ChatModel
from langchain_openai import OpenAIEmbeddings as _EmbeddingModel

_LLM_MODEL      = "gpt-4o-mini"
_EMBED_MODEL    = "text-embedding-3-small"
_MAX_TOKENS_KEY = "max_tokens"          # kwarg name for capping response length
_JSON_BIND_ARGS = {"response_format": {"type": "json_object"}}  # forces JSON output

# ── B. Google Gemini ─────────────────────────────────────────────────────────
# from langchain_google_genai import ChatGoogleGenerativeAI as _ChatModel
# from langchain_google_genai import GoogleGenerativeAIEmbeddings as _EmbeddingModel
#
# _LLM_MODEL      = "gemini-1.5-flash"
# _EMBED_MODEL    = "models/text-embedding-004"
# _MAX_TOKENS_KEY = "max_output_tokens"
# _JSON_BIND_ARGS = {"response_mime_type": "application/json"}

# ─────────────────────────────────────────────────────────────────────────────


def get_llm(temperature: float = 0, max_tokens: int | None = None):
    """
    Return the configured chat LLM.

    Args:
        temperature: 0 = deterministic, 1 = creative. Default 0.
        max_tokens:  Cap on response length. Provider-specific kwarg is
                     handled here so calling code stays provider-agnostic.
    """
    kwargs: dict = {"model": _LLM_MODEL, "temperature": temperature}
    if max_tokens is not None:
        kwargs[_MAX_TOKENS_KEY] = max_tokens
    return _ChatModel(**kwargs)


def get_embeddings():
    """Return the configured text-embedding model."""
    return _EmbeddingModel(model=_EMBED_MODEL)


def get_json_llm(base_llm=None):
    """
    Return an LLM pre-configured to emit JSON.
    Pass an existing llm instance to avoid constructing a second one.
    """
    lm = base_llm if base_llm is not None else get_llm()
    return lm.bind(**_JSON_BIND_ARGS)
