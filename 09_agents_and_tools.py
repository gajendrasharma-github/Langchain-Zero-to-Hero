# Module 09 — Agents and Tools
# ==============================
# Concept  : Letting the LLM decide which tools to call and when.
# Covers   : @tool decorator, Pydantic input schemas, bind_tools,
#            the tool-calling loop, direct tool invocation,
#            safe math eval (AST-based), FAISS-backed knowledge search
# Run      : python 09_agents_and_tools.py
# Requires : API key in .env  (see .env.example)
#
# Provider : controlled entirely by llm_provider.py.
#
# This module uses bind_tools + an explicit loop rather than the deprecated
# create_react_agent + AgentExecutor pattern. Understanding the loop at
# this level makes debugging production agents significantly easier.
#
# Verified against langchain-core==0.3.21, pydantic==2.10.0

import ast
import json
import operator as _op
from datetime import datetime
from pathlib import Path
from pydantic import BaseModel, Field
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from llm_provider import get_llm, get_embeddings


# ── Safe math evaluator ──────────────────────────────────────────────────────
#
# Using eval() — even with {"__builtins__": {}} — is not safe. Python's
# introspection lets crafted input escape the sandbox via object hierarchy
# tricks. This AST-based evaluator only allows numeric literals and the
# five basic arithmetic operators; anything else raises ValueError.

_SAFE_OPS = {
    ast.Add:  _op.add,
    ast.Sub:  _op.sub,
    ast.Mult: _op.mul,
    ast.Div:  _op.truediv,
    ast.Pow:  _op.pow,
    ast.Mod:  _op.mod,
    ast.USub: _op.neg,
}

def _safe_eval(node: ast.expr) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported operation: {ast.dump(node)}")

def safe_math(expression: str) -> float:
    tree = ast.parse(expression.strip(), mode="eval")
    return _safe_eval(tree.body)


# ── FAISS-backed knowledge base ──────────────────────────────────────────────
#
# Module 08 saved a FAISS index to faiss_index/.
# If it exists we reuse it (no re-embedding cost).
# If not, we build a small index from the strings below.
# This turns search_knowledge_base into a real semantic search tool instead
# of a hardcoded dict — the same pattern used in the full RAG pipeline.

_KB_TEXTS = [
    "LangChain is a Python framework for composing LLM applications. Core: Runnables connected with |.",
    "LangGraph builds stateful agent graphs. Extends LangChain with cycle and state management primitives.",
    "FAISS (Facebook AI Similarity Search) is a library for fast approximate nearest-neighbor search.",
    "RAG (Retrieval-Augmented Generation) grounds LLM outputs in retrieved documents, reducing hallucination.",
    "Embeddings are dense vector representations of text. Similar meaning produces similar vector direction.",
    "RAGAS is an evaluation framework for RAG pipelines. Measures faithfulness, answer relevance, context precision/recall.",
    "Chunk size in a RAG pipeline controls the precision-recall tradeoff in retrieval.",
    "Fine-tuning updates model weights on task-specific data. RAG retrieves without updating weights.",
    "The lost-in-the-middle problem: LLMs attend more to context at the start and end of the window.",
    "MMR (Maximal Marginal Relevance) diversifies retrieved results, preventing redundant chunks.",
]

_FAISS_DIR  = "faiss_index"
_embeddings = get_embeddings()

if Path(_FAISS_DIR).exists():
    _kb_vs = FAISS.load_local(
        _FAISS_DIR, _embeddings, allow_dangerous_deserialization=True
    )
else:
    _kb_vs = FAISS.from_texts(_KB_TEXTS, _embeddings)

_kb_retriever = _kb_vs.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 2},
)


# --- 1. Defining tools -------------------------------------------------------
#
# @tool registers a function as a LangChain tool and:
#   1. Uses the function name as the tool name
#   2. Uses the docstring as the description (the LLM reads this to decide
#      whether and when to call the tool)
#   3. Infers the JSON input schema from type annotations
#
# Write docstrings carefully. They directly influence the LLM's decisions.

print("1. Tool definitions")

@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression containing only numbers and operators
    (+, -, *, /, **, %). No variables, no function calls, no imports.
    Examples: '2 + 2', '15 * 7', '2 ** 10', '100 / 4 + 5'."""
    try:
        result = safe_math(expression)
        # Return int string when result is a whole number
        return str(int(result)) if result == int(result) else str(result)
    except Exception as e:
        return f"Error: {e}"

@tool
def get_current_utc_time() -> str:
    """Returns the current date and time in UTC.
    Use this when the user asks about the current time or date."""
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

@tool
def search_knowledge_base(query: str) -> str:
    """Search internal documentation for information about AI/ML tools and concepts.
    Topics covered: LangChain, LangGraph, FAISS, RAG, embeddings, RAGAS, chunking, MMR.
    Returns semantically relevant descriptions. Use for factual AI/ML questions."""
    docs = _kb_retriever.invoke(query)
    if not docs:
        return f"No information found for: {query}"
    return "\n\n".join(doc.page_content for doc in docs)

# Inspect the schema the LLM receives
print(f"name       : {calculator.name}")
print(f"description: {calculator.description[:80]}")
schema = calculator.args_schema.model_json_schema()
print(f"schema     : {json.dumps(schema, indent=2)[:180]}")
print()


# --- 2. Pydantic input schemas for multi-parameter tools ---------------------
#
# For tools with multiple parameters, define the input as a Pydantic model.
# This gives the LLM an exact typed schema and validates its arguments.

print("2. Pydantic tool schema")

class UnitConversionInput(BaseModel):
    value:     float = Field(description="The numeric value to convert")
    from_unit: str   = Field(description="Source unit: 'celsius', 'fahrenheit', 'km', 'miles'")
    to_unit:   str   = Field(description="Target unit: 'celsius', 'fahrenheit', 'km', 'miles'")

@tool(args_schema=UnitConversionInput)
def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a value between temperature or distance units.
    Supports: celsius <-> fahrenheit, km <-> miles."""
    table = {
        ("celsius",    "fahrenheit"): lambda v: v * 9 / 5 + 32,
        ("fahrenheit", "celsius"):    lambda v: (v - 32) * 5 / 9,
        ("km",         "miles"):      lambda v: v * 0.621371,
        ("miles",      "km"):         lambda v: v * 1.60934,
    }
    key = (from_unit.lower(), to_unit.lower())
    if key not in table:
        return f"Conversion {from_unit} -> {to_unit} is not supported."
    return f"{value} {from_unit} = {table[key](value):.4f} {to_unit}"

print(json.dumps(convert_units.args_schema.model_json_schema(), indent=2))
print()


# --- 3. bind_tools -----------------------------------------------------------
#
# bind_tools() attaches tool definitions to an LLM instance.
# The LLM can then return AIMessages that contain tool_calls — structured
# requests to execute specific tools with specific arguments.
#
# The LLM does not execute tools. It requests them.
# Your code executes them. This separation is important for security.

print("3. bind_tools")

llm = get_llm()
tools = [calculator, get_current_utc_time, search_knowledge_base, convert_units]
llm_with_tools = llm.bind_tools(tools)

response = llm_with_tools.invoke("What is 2 to the power of 15?")
print("has tool_calls:", bool(response.tool_calls))
if response.tool_calls:
    for tc in response.tool_calls:
        print(f"  tool={tc['name']}, args={tc['args']}")
print()


# --- 4. The tool-calling loop ------------------------------------------------
#
# The agent loop:
#   1. Send messages to the LLM with tools bound
#   2. If the response has tool_calls, execute each one
#   3. Append results as ToolMessages with matching tool_call_id
#   4. Send the updated message list back to the LLM
#   5. Repeat until the response has no tool_calls (final answer)
#
# The tool_call_id links each ToolMessage to the specific tool call it answers.
# The model uses this to associate results with requests in multi-tool turns.

print("4. Tool-calling loop")

tool_map = {t.name: t for t in tools}

def run_agent(question: str, max_iterations: int = 6) -> str:
    messages = [HumanMessage(content=question)]

    for i in range(max_iterations):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            return response.content

        for tc in response.tool_calls:
            name    = tc["name"]
            args    = tc["args"]
            call_id = tc["id"]

            print(f"  [iter {i+1}] {name}({args})")

            result = tool_map[name].invoke(args) if name in tool_map else f"unknown tool: {name}"
            messages.append(ToolMessage(content=str(result), tool_call_id=call_id))

    return "Max iterations reached."

questions = [
    "What is 847 multiplied by 23?",
    "What time is it in UTC right now?",
    "What is LangGraph, and what is 100 Celsius in Fahrenheit?",
    "What is RAG and how does it reduce hallucination?",   # uses semantic search
]

for q in questions:
    print(f"\nQ: {q}")
    print(f"A: {run_agent(q)}")

print()


# --- 5. Agents vs chains -----------------------------------------------------
#
# Use a chain when the steps are known at design time, you need predictability,
# or the task is data transformation with a fixed structure.
#
# Use an agent when the steps must be determined at runtime, the task is
# open-ended (research, analysis requiring different tools for different inputs),
# or you genuinely cannot know the tool sequence in advance.
#
# Most production systems use chains for the common case and agents only
# for the subset of tasks that need dynamic reasoning. An agent that always
# calls the same tools in the same order is a chain with extra overhead.

print("5. Direct invocation (no agent)")

r1 = calculator.invoke({"expression": "365 * 24 * 60"})
r2 = convert_units.invoke({"value": 37.0, "from_unit": "celsius", "to_unit": "fahrenheit"})
print(r1)
print(r2)

# Self-check: verify the safe math evaluator
assert safe_math("2 + 2") == 4.0
assert safe_math("2 ** 10") == 1024.0
assert safe_math("100 / 4 + 5") == 30.0
try:
    safe_math("__import__('os').system('echo hacked')")
    assert False, "Should have raised ValueError"
except (ValueError, AttributeError):
    pass   # correctly blocked

print("\nAll assertions passed.")
