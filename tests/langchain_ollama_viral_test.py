import os
import time

try:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_openai import ChatOpenAI
except ImportError:
    print("Please install requirements: pip install langchain langchain-openai")
    import sys
    sys.exit(1)

from llm_debugger import llm_debug

# ---------------------------------------------------------------------
# BEST PRACTICE FOR OLLAMA + LLM_DEBUGGER:
# Because `llm-debugger`'s Auto-Fix and Wallet Trackers natively patch 
# the OpenAI pip library, the most robust way to debug local Ollama 
# is to use Langchain's `ChatOpenAI` pointed at the local Ollama server!
# ---------------------------------------------------------------------

# Ollama exposes an OpenAI-compatible endpoint at /v1.
llm = ChatOpenAI(
    base_url="http://localhost:11434/v1", 
    api_key="ollama", # Required by library, but Ollama ignores it 
    model="granite4:latest", 
    temperature=0
)

# Note: For Auto-Fix to work perfectly, you need a real OPENAI_API_KEY 
# exported so the debugger can call the cheap healer model securely.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = "sk-fakekeyfor1234localtesting1234"

print("="*60)
print(" 1. Ollama: Testing PII Redaction Shield ")
print("="*60)

# A bad prompt: No specific task (Prompt Lint FAIL) and contains a leaked AWS Key
bad_prompt = ChatPromptTemplate.from_template(
    "Here is some text: user just logged in. Also my AWS key is AKIA1234567890ABCDEF."
)

chain1 = bad_prompt | llm | StrOutputParser()

with llm_debug(redact_pii=True, enable_cli=True, debug_name="Ollama-PII"):
    try:
        print("Invoking local granite4:latest via Ollama...")
        # Note: If Ollama responds slowly, this could take a few seconds
        response1 = chain1.invoke({})
        print("Model Response:\n", response1)
    except Exception as e:
        print(f"Call failed (expected if Ollama Server is offline): {e.__class__.__name__} - {e}")

print("\n" + "="*60)
print(" 2. Ollama: Testing Wallet Protector (Budgeting) ")
print("="*60)
# Because Ollama models are local and free, the debugger accurately tags them with $0.00 cost!
# We can confirm this by setting a budget of 0.000001, and ensuring it DOES NOT crash.
good_prompt = ChatPromptTemplate.from_template("Write a one-sentence poem about space.")
chain2 = good_prompt | llm | StrOutputParser()

try:
    with llm_debug(max_budget=0.0000001, enable_cli=True, debug_name="Ollama-Wallet"):
        print("Executing free local call...")
        chain2.invoke({})
        print("\n✅ Success! Call succeeded because Ollama usage is $0.00!")
except Exception as e:
    print(f"\nCall failed unexpectedly: {e.__class__.__name__} - {e}")
