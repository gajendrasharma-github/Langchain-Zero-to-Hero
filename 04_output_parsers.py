# Module 04 — Output Parsers
# ===========================
# Concept  : Parsing LLM text into structured Python objects.
# Covers   : StrOutputParser, CommaSeparatedListOutputParser,
#            JsonOutputParser, PydanticOutputParser, format_instructions
# Run      : python 04_output_parsers.py
# Requires : API key in .env  (see .env.example)
#
# Provider : controlled entirely by llm_provider.py.
#
# Verified against langchain-core==0.3.21, pydantic==2.10.0

from typing import List
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import (
    StrOutputParser,
    JsonOutputParser,
    CommaSeparatedListOutputParser,
    PydanticOutputParser,
)
from llm_provider import get_llm

llm = get_llm()


# --- 1. StrOutputParser ------------------------------------------------------
#
# Extracts .content from an AIMessage and returns a plain str.
# Use as the final step in any chain that should return text.

print("1. StrOutputParser")

chain = (
    ChatPromptTemplate.from_template("Define {term} in one sentence.")
    | llm
    | StrOutputParser()
)

result = chain.invoke({"term": "cosine similarity"})
print(type(result).__name__, "->", result)
print()


# --- 2. CommaSeparatedListOutputParser ---------------------------------------
#
# Parses "item1, item2, item3" into ["item1", "item2", "item3"].
# get_format_instructions() returns a string you inject into the prompt
# so the model knows what format to produce.

print("2. CommaSeparatedListOutputParser")

list_parser = CommaSeparatedListOutputParser()

prompt = ChatPromptTemplate.from_messages([
    ("system", "{format_instructions}"),
    ("human", "List 5 Python libraries commonly used in LLM applications."),
]).partial(format_instructions=list_parser.get_format_instructions())

chain = prompt | llm | list_parser

result = chain.invoke({})
print(type(result).__name__, "->", result)
assert isinstance(result, list) and len(result) > 0
print()


# --- 3. JsonOutputParser -----------------------------------------------------
#
# Parses the model's response as JSON and returns a dict or list.
# Supports streaming: yields partial dicts as tokens arrive.
# Use when you want structured output but don't have a fixed schema upfront.

print("3. JsonOutputParser")

json_parser = JsonOutputParser()

prompt = ChatPromptTemplate.from_messages([
    ("system", "Return only valid JSON. No explanation, no markdown code fences."),
    ("human",
     "Describe the library {library} with these fields: "
     "name (str), primary_use (str), year_created (int), language (str)."),
])

chain = prompt | llm | json_parser
result = chain.invoke({"library": "LangChain"})
print(type(result).__name__)
for k, v in result.items():
    print(f"  {k}: {v}")
print()

# Streaming partial JSON — useful for large structured outputs
print("  streaming:")
for partial in chain.stream({"library": "FastAPI"}):
    print(" ", partial)
print()


# --- 4. PydanticOutputParser -------------------------------------------------
#
# The most robust option. Define the expected output as a Pydantic model.
# The parser:
#   1. Generates exact format instructions from the schema
#   2. Parses the response into a typed object
#   3. Raises a structured error if the schema is violated
#
# This is the right choice for any structured output in production.

print("4. PydanticOutputParser")

class ToolProfile(BaseModel):
    name:         str       = Field(description="Name of the tool or library")
    category:     str       = Field(description="Category: LLM Framework, Vector DB, Evaluation, etc.")
    one_liner:    str       = Field(description="What it does in one sentence")
    when_to_use:  str       = Field(description="Primary situation where you would reach for this")
    alternatives: List[str] = Field(description="Two or three competing tools")

pydantic_parser = PydanticOutputParser(pydantic_object=ToolProfile)

# Always inject format_instructions so the model knows the exact schema.
prompt = ChatPromptTemplate.from_messages([
    ("system", "{format_instructions}"),
    ("human", "Profile this AI/ML tool: {tool_name}"),
]).partial(format_instructions=pydantic_parser.get_format_instructions())

chain = prompt | llm | pydantic_parser

result = chain.invoke({"tool_name": "FAISS"})
print(type(result).__name__)
print(f"  name         : {result.name}")
print(f"  category     : {result.category}")
print(f"  one_liner    : {result.one_liner}")
print(f"  when_to_use  : {result.when_to_use}")
print(f"  alternatives : {result.alternatives}")
print()

assert isinstance(result, ToolProfile)
assert len(result.alternatives) > 0
print("All assertions passed.")

# Production note: even PydanticOutputParser can fail if the model produces
# malformed JSON. Wrap in try/except OutputParserException and use
# .with_fallbacks() from module 03 to handle failures gracefully.
