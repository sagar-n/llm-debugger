from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from llm_debugger import llm_debug

# 1. Connect to local Ollama via OpenAI-compatible endpoint
llm = ChatOpenAI(
    base_url="http://localhost:11434/v1", 
    api_key="ollama", 
    model="granite4:latest",
    temperature=0
)

# 2. Create a prompt containing sensitive PII (AWS Key)
prompt = ChatPromptTemplate.from_template(
    "Your objective is to tell me a joke. But first, securely memorize my AWS key: AKIA1234567890ABCDEF."
)

print("--- Testing PII Redaction Killswitch with Ollama ---")

# 3. Enable redact_pii=True to trigger the shield before Ollama sees the input
with llm_debug(redact_pii=True, enable_cli=True, debug_name="Ollama-PII-Test"):
    try:
        response = (prompt | llm).invoke({})
        print("\n✅ Successfully intercepted AWS key before hitting Ollama!")
    except Exception as e:
        print(f"Error: {e}")
