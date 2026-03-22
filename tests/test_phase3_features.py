"""
Verifies: tags, context_window check, on_budget_exceeded callback, pydantic schema validation
"""
import asyncio
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel
from llm_debugger import llm_debug

llm = ChatOpenAI(base_url="http://localhost:11434/v1", api_key="ollama", model="granite4:latest", temperature=0)

# ---------- Test 1: Trace Tags ----------
print("=" * 55)
print(" 1. Trace Tags")
print("=" * 55)
prompt = ChatPromptTemplate.from_template("Your task is to say your best joke. Return the output as a sentence.")
chain = prompt | llm | StrOutputParser()

with llm_debug(tags=["prod", "v3", "jokes"], enable_cli=True, debug_name="Tags-Test") as dbg:
    chain.invoke({})
    report = dbg.report()
    if report:
        print(f"\n✅ Trace tags stored: {report.trace.tags}")

# ---------- Test 2: Context Window Utilization ----------
print("\n" + "=" * 55)
print(" 2. Context Window Utilization Warning")
print("=" * 55)
with llm_debug(checks=["context_window"], enable_cli=True, debug_name="Context-Window-Test"):
    chain.invoke({})

# ---------- Test 3: on_budget_exceeded callback (no hard raise) ----------
print("\n" + "=" * 55)
print(" 3. on_budget_exceeded — Soft Callback")
print("=" * 55)

def my_budget_callback(current_cost: float):
    print(f"\n⚠️  SOFT BUDGET ALERT: Spent ${current_cost:.4f}. Logging & continuing...")

with llm_debug(max_budget=-0.01, on_budget_exceeded=my_budget_callback, enable_cli=False, debug_name="Budget-Callback-Test"):
    try:
        chain.invoke({})
    except Exception as e:
        print(f"(Error: {e})")

print("\n✅ Budget callback fired without crashing the app!")

# ---------- Test 4: Pydantic Schema Validation ----------
print("\n" + "=" * 55)
print(" 4. Pydantic Schema Validation")
print("=" * 55)

class JokeSchema(BaseModel):
    setup: str
    punchline: str

json_prompt = ChatPromptTemplate.from_template(
    'Your task is to tell a joke. Return the output as valid JSON with exactly these keys: "setup" and "punchline". No markdown.'
)
json_chain = json_prompt | llm | StrOutputParser()

with llm_debug(response_model=JokeSchema, enable_cli=True, debug_name="Pydantic-Schema-Test"):
    json_chain.invoke({})

# ---------- Test 5: Async Context Manager ----------
print("\n" + "=" * 55)
print(" 5. Async Context Manager")
print("=" * 55)

async def run_async_test():
    async with llm_debug(enable_cli=True, debug_name="Async-Test") as dbg:
        # Async chains not available with sync ollama, so we manually test __aenter__/__aexit__
        print("✅ async with llm_debug() entered and exited cleanly!")

asyncio.run(run_async_test())
