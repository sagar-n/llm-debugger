import os
import time

# Make sure to pip install langgraph if you haven't! (pip install langgraph langchain-openai)
try:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.messages import HumanMessage
    from langchain_core.output_parsers import StrOutputParser
    from langchain_openai import ChatOpenAI
    from langgraph.graph import START, StateGraph, MessagesState
except ImportError:
    print("Please install requirements: pip install langchain langchain-openai langgraph")
    import sys
    sys.exit(1)

from llm_debugger import llm_debug
from llm_debugger.patcher import BudgetExceededError

# IMPORTANT: You must have OPENAI_API_KEY set for everything to run successfully.
if not os.environ.get("OPENAI_API_KEY"):
    print("⚠️ WARNING: OPENAI_API_KEY is not set. Network calls will fail, but the debugger shields (PII & Wallet) and UI will still engage!\n")
    os.environ["OPENAI_API_KEY"] = "sk-fakekeyfor1234localtesting1234"

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

print("="*60)
print(" 1. Testing PII Redaction ")
print("="*60)
# A bad prompt: No specific task (Prompt Lint FAIL) and contains a leaked AWS Key
bad_prompt = ChatPromptTemplate.from_template(
    "Here is some text: user just logged in. Also my AWS key is AKIA1234567890ABCDEF."
)

chain1 = bad_prompt | llm | StrOutputParser()

# Wrapping LangChain in llm_debug patches all underlying OpenAI calls automatically
with llm_debug(redact_pii=True, enable_cli=True, debug_name="LangChain-PII"):
    try:
        response1 = chain1.invoke({})
        print("Model Response:\n", response1)
    except Exception as e:
        print(f"Call failed (expected if no API key): {e.__class__.__name__}")

time.sleep(1)

print("\n" + "="*60)
print(" 2. Testing Wallet Protector (Budgeting) ")
print("="*60)
good_prompt = ChatPromptTemplate.from_template("Write a long poem about the ocean. Output your answer in uppercase.")
chain2 = good_prompt | llm | StrOutputParser()

try:
    # Set an impossibly low budget
    with llm_debug(max_budget=0.00000001, enable_cli=True, debug_name="LangChain-Wallet"):
        print("Making first expensive call...")
        chain2.invoke({})
        
        print("Making second call, should block before network...")
        chain2.invoke({})
except BudgetExceededError as e:
    print(f"\n✅ Successfully blocked by Wallet Protector: {e}")
except Exception as e:
    print(f"\nCall failed: {e.__class__.__name__}")


print("\n" + "="*60)
print(" 3. Testing LangGraph Graph with PII Redaction ")
print("="*60)
def call_model(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"])]}

graph = StateGraph(MessagesState)
graph.add_node("model", call_model)
graph.add_edge(START, "model")
app = graph.compile()

try:
    with llm_debug(redact_pii=True, enable_cli=True, debug_name="LangGraph-Example"):
        # We pass an SSN in the user message
        res = app.invoke({"messages": [HumanMessage(content="My social security number is 123-45-6789. Can you tell me my fortune?")]})
        print("Graph Response:\n", res["messages"][-1].content)
except Exception as e:
    print(f"Graph failed (expected if no API key): {e.__class__.__name__}")


print("\n" + "="*60)
print(" 4. Testing Time-Travel CLI Replay ")
print("="*60)
print("All traces from this script execution have been saved localy to `.llm_traces/traces.jsonl`.")
print("To inspect and replay your failed traces with a different model, run:")
print("  llm-debug replay <insert-trace-id-from-above> --model gpt-4")

