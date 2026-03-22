import os
import time
from datetime import datetime

os.environ["USER_AGENT"] = "llm-debugger/0.1"

def log(step, message, data=None):
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [{step}] {message}")
    if data is not None:
        print(data)


# Loaders
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

start = time.time()
docs = [WebBaseLoader(url).load() for url in urls]
docs_list = [item for sublist in docs for item in sublist]
log("LOADER", f"Loaded {len(docs_list)} documents", urls)
log("LOADER", "Time taken", f"{time.time() - start:.2f}s")


# Splitter
start = time.time()
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250,
    chunk_overlap=0
)

doc_splits = text_splitter.split_documents(docs_list)
log("SPLITTER", f"Created {len(doc_splits)} chunks")
log("SPLITTER", "Sample chunk", doc_splits[0].page_content[:200])
log("SPLITTER", "Time taken", f"{time.time() - start:.2f}s")


# Embeddings
from langchain_ollama import OllamaEmbeddings

start = time.time()
embedding = OllamaEmbeddings(model="nomic-embed-text")
log("EMBEDDING", "Using model", "nomic-embed-text")
log("EMBEDDING", "Init time", f"{time.time() - start:.2f}s")


# Vector store
from langchain_community.vectorstores import Chroma

start = time.time()
vectorstore = Chroma.from_documents(
    documents=doc_splits,
    embedding=embedding
)
log("VECTORSTORE", "Chroma initialized")
log("VECTORSTORE", "Time taken", f"{time.time() - start:.2f}s")

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})


# LLM
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = PromptTemplate(
    template="""You are an assistant for question-answering tasks.
Use the following documents to answer the question.
If you don't know the answer, just say that you don't know.
Use three sentences maximum and keep the answer concise.

Question: {question}
Documents: {documents}
Answer:""",
    input_variables=["question", "documents"],
)


import llm_debugger as dbg

dbg.auto_instrument(
    enable_cli=True,
    checks=["rag"],
    debug_name="rag-test",
    tags=["rag", "ollama"],
)

llm = ChatOllama(
    model="qwen2.5:7b ",
    temperature=0,
)


rag_chain = prompt | llm | StrOutputParser()


# App
class RAGApplication:
    def __init__(self, retriever, rag_chain):
        self.retriever = retriever
        self.rag_chain = rag_chain

    def run(self, question):
        log("QUERY", f"User question: {question}")

        # Retrieval
        start = time.time()
        documents = self.retriever.invoke(question)
        log("RETRIEVER", f"Retrieved {len(documents)} documents")
        log("RETRIEVER", "Time taken", f"{time.time() - start:.2f}s")

        # Show top doc preview
        for i, doc in enumerate(documents):
            log(f"DOC {i+1}", "Preview", doc.page_content[:150])

        # Prepare context
        doc_texts = "\n".join([doc.page_content for doc in documents])

        # Prompt size insight
        log("PROMPT", "Characters in context", len(doc_texts))

        # LLM call
        start = time.time()
        answer = self.rag_chain.invoke({
            "question": question,
            "documents": doc_texts
        },
       
        )
        log("LLM", "Time taken", f"{time.time() - start:.2f}s")

        log("ANSWER", answer)

        return answer


# Run
rag_application = RAGApplication(retriever, rag_chain)

question = "What is prompt engineering?"
answer = rag_application.run(question)

print("\nFinal Answer:", answer)
