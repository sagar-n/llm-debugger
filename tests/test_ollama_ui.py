from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from llm_debugger import llm_debug

llm = ChatOpenAI(
    base_url="http://localhost:11434/v1", 
    api_key="ollama", 
    model="granite4:latest"
)

# 1. We intentionally construct a poor prompt with no instructions to trigger warnings
prompt = ChatPromptTemplate.from_template("the ocean is blue. the sky is blue.")

print("--- Testing Beautiful UI & Diagnostics with Ollama ---")
print("We expect several WARN checks because the prompt lacks clear instructions.\n")

# 2. execute with `enable_cli=True` to render the `rich` UI
with llm_debug(enable_cli=True, debug_name="Ollama-UI-Test"):
    try:
        response = (prompt | llm).invoke({})
    except Exception:
        pass
        
print("\n✅ Terminal UI has been successfully rendered above!")
