from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from llm_debugger import llm_debug
from llm_debugger.patcher import BudgetExceededError

llm = ChatOpenAI(
    base_url="http://localhost:11434/v1", 
    api_key="ollama", 
    model="granite4:latest"
)

prompt = ChatPromptTemplate.from_template("Your task is to say hello.")
chain = prompt | llm

print("--- Testing Wallet Protector Killswitch with Ollama ---")
try:
    # 1. We set the budget to -0.01 to intentionally trigger an immediate block
    # (Since local Ollama usage costs $0.00, we use a negative budget to simulate an exceeded budget)
    with llm_debug(max_budget=-0.01, enable_cli=True, debug_name="Ollama-Wallet-Test"):
        print("Attempting to run Ollama with exhausted budget...")
        chain.invoke({})
        print("❌ This should not print! The killswitch failed.")
        
except BudgetExceededError as e:
    print(f"\n✅ KILLSWITCH ACTIVATED: {e}")
    print("The request was blocked entirely. No tokens were sent to the LLM.")
except Exception as e:
    print(f"Call failed: {e}")
