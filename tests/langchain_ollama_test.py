from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import PromptTemplate
from llm_debugger.langchain import LLMDebuggerCallbackHandler

# 1. Create the debugger callback
debugger_cb = LLMDebuggerCallbackHandler(
    checks=["prompt_lint", "hallucination"], 
    debug_name="ollama_test"
)

# 2. Initialize your local Ollama model 
# (Make sure you have Ollama running and the model pulled, e.g., `ollama pull llama3`)
llm = ChatOllama(model="granite4:latest", temperature=0.7)

prompt = PromptTemplate.from_template("Tell me a confident story about {topic}")
chain = prompt | llm

# 3. Execute with the callback
print("Invoking Ollama...")
result = chain.invoke(
    {"topic": "the back of the Mona Lisa"},
    config={"callbacks": [debugger_cb]}
)

print("\n--- Final Output ---")
# ChatOllama returns an AIMessage, so we print its content
print(result.content)
