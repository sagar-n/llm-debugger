import os
import json

try:
    from langchain_core.prompts import PromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_openai import ChatOpenAI
except ImportError:
    print("Please install requirements: pip install langchain langchain-openai")
    import sys
    sys.exit(1)

from llm_debugger import llm_debug

# Ollama exposes an OpenAI-compatible endpoint at /v1.
llm = ChatOpenAI(
    base_url="http://localhost:11434/v1", 
    api_key="ollama", # Required by library, but Ollama ignores it 
    model="granite4:latest", # using a common standard local model
    temperature=0
)

# 1. A Simple In-Memory "Vector Store" Retriever
# In a real app, this would be Chroma, FAISS, Pinecone, or Qdrant.
mock_database = [
    {"doc_id": "paris_01", "text": "Paris is the capital and most populous city of France."},
    {"doc_id": "paris_02", "text": "The Eiffel Tower was constructed from 1887 to 1889 as the centerpiece of the 1889 World's Fair in Paris."},
    {"doc_id": "rome_01", "text": "Rome is the capital city of Italy."},
]

def retrieve(query: str, top_k: int = 2) -> list:
    print(f"🔎 Retrieving context for: '{query}'")
    # Trivial keyword matching instead of real embeddings for this local demo
    scored = []
    for doc in mock_database:
        score = sum(1 for word in query.lower().split() if word in doc["text"].lower())
        scored.append((score, doc))
    
    scored.sort(key=lambda x: x[0], reverse=True)
    results = [doc for score, doc in scored[:top_k]]
    return results

# 2. RAG Execution with Debugger
def run_rag_query(query: str, gt_ids: list = None):
    # Enable RAG tracing by passing `trace_rag=True`
    with llm_debug(
        trace_rag=True,
        tags=["rag", "local", "dev"],
        conversation_id="chat-rag-test-1",
    ) as debugger:
        
        # A. Execute Retrieval
        retrieved_docs = retrieve(query)
        
        # B. 🚨 Hook the RAG data into the debugger!
        # This attaches the retrieval context mathematically to the NEXT LLM call
        debugger.record_rag({
            "query": query,
            "retrieved": [{"id": d["doc_id"], "text": d["text"]} for d in retrieved_docs],
            "ground_truth_ids": gt_ids or [] # Optional: used for MRR, MAP, Recall scoring
        })
        
        # C. Format context for Langchain
        context_str = "\\n\\n".join([f"Source [{d['doc_id']}]: {d['text']}" for d in retrieved_docs])
        
        # D. Run Langchain generation!
        prompt = PromptTemplate.from_template(
            "Answer the question based strictly on the provided context.\n\nContext:\n{context}\n\nQuestion: {question}"
        )
        chain = prompt | llm | StrOutputParser()
        
        print("🤖 Generating response via local Ollama...")
        try:
            response = chain.invoke({"context": context_str, "question": query})
            print("\\n✨ Final Answer:")
            print(response)
        except Exception as e:
            print(f"\\n❌ Generation failed (Is Ollama running with llama3.2?): {e}")

if __name__ == "__main__":
    print("="*60)
    print(" Testing RAG Pipeline + Debugger with Ollama")
    print("="*60)
    
    # Query 1: Perfect retrieval match
    run_rag_query(
        query="When was the Eiffel Tower constructed?", 
        gt_ids=["paris_02"] # We expect the retriever to pull paris_02
    )
    
    print("\\n" + "="*60)
    
    # Query 2: Hallucination / Poor Retrieval Test
    run_rag_query(
        query="What is the capital of Spain?", 
        gt_ids=["madrid_01"] # Ground truth missing from DB!
    )
    
    print("\\n" + "="*60)
    print("✅ RAG Traces captured! Open the dashboard at http://localhost:7777 to see:")
    print("   1. RAG Retrieval Metrics (Precision/Recall/MRR)")
    print("   2. RAG Hallucination & Grounding Coverage Scores")
