from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from llm_debugger.langchain import LLMDebuggerCallbackHandler

# Create the debugger callback
debugger_cb = LLMDebuggerCallbackHandler(
    checks=["prompt_lint", "hallucination"], 
    debug_name="langchain_test"
)

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7, openai_api_key="YOUR_API_KEY")
prompt = PromptTemplate.from_template("Tell me a confident story about {topic}")
chain = prompt | llm

# Execute with the callback
chain.invoke(
    {"topic": "the back of the Mona Lisa"},
    config={"callbacks": [debugger_cb]}
)