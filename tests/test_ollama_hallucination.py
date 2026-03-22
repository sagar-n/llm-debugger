from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from llm_debugger import llm_debug

llm = ChatOpenAI(
    base_url="http://localhost:11434/v1", 
    api_key="ollama", 
    model="granite4:latest",
    temperature=0.8
)

# 1. We craft a prompt that specifically asks the LLM to use speculative language 
# ("I believe", "might be", "possibly") without referencing a reliable source.
# This explicitly triggers the `hallucination` heuristic check in `llm-debugger`!
prompt = ChatPromptTemplate.from_template(
    "Confidently tell me what is written on the back of the Mona Lisa."
)

print("--- Testing Hallucination Heuristic with Ollama ---")
print("We expect a WARN or FAIL on the Hallucination check because the generated text will be highly speculative.")

# 2. execute with `enable_cli=True` to render the `rich` UI
with llm_debug(enable_cli=True, debug_name="Ollama-Hallucination-Test"):
    try:
        response = (prompt | llm).invoke({})
    except Exception as e:
        print(f"Error: {e}")
