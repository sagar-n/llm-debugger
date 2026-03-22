import asyncio
import json
import os

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever

from llm_debugger import auto_instrument, disable_auto_instrument, is_auto_instrumented


def _build_chain():
    prompt = ChatPromptTemplate.from_template("Answer briefly: {question}")
    llm = FakeListChatModel(responses=["Paris"])
    return prompt | llm | StrOutputParser()


def _read_traces():
    with open(".llm_traces/traces.jsonl", "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class DummyRetriever(BaseRetriever):
    docs: list[Document]

    def _get_relevant_documents(self, query: str):
        return self.docs


def test_auto_instrument_captures_sync_langchain_trace(tmp_path):
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        auto_instrument(enable_cli=False, debug_name="auto-sync")
        assert is_auto_instrumented() is True

        result = _build_chain().invoke({"question": "What is the capital of France?"})

        assert result == "Paris"
        traces = _read_traces()
        assert len(traces) == 1
        assert traces[0]["response_text"] == "Paris"
    finally:
        disable_auto_instrument()
        os.chdir(old_cwd)


def test_auto_instrument_persists_tags(tmp_path):
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        auto_instrument(enable_cli=False, debug_name="auto-tags", tags=["rag", "ollama"])

        result = _build_chain().invoke({"question": "What is the capital of France?"})

        assert result == "Paris"
        traces = _read_traces()
        assert traces[0]["tags"] == ["rag", "ollama"]
    finally:
        disable_auto_instrument()
        os.chdir(old_cwd)


def test_auto_instrument_preserves_user_callbacks(tmp_path):
    class RecordingCallback(BaseCallbackHandler):
        def __init__(self):
            self.started = False

        def on_chat_model_start(self, *args, **kwargs):
            self.started = True

    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        user_callback = RecordingCallback()
        auto_instrument(enable_cli=False, debug_name="auto-callbacks")

        _build_chain().invoke(
            {"question": "What is the capital of France?"},
            config={"callbacks": [user_callback]},
        )

        traces = _read_traces()
        assert user_callback.started is True
        assert len(traces) == 1
    finally:
        disable_auto_instrument()
        os.chdir(old_cwd)


def test_auto_instrument_captures_async_langchain_trace(tmp_path):
    async def run():
        result = await _build_chain().ainvoke({"question": "What is the capital of France?"})
        assert result == "Paris"

    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        auto_instrument(enable_cli=False, debug_name="auto-async")
        asyncio.run(run())

        traces = _read_traces()
        assert len(traces) == 1
        assert traces[0]["response_text"] == "Paris"
    finally:
        disable_auto_instrument()
        os.chdir(old_cwd)


def test_auto_instrument_links_retrieval_to_next_llm_call(tmp_path):
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        auto_instrument(enable_cli=False, checks=["rag"], debug_name="auto-rag")

        retriever = DummyRetriever(
            docs=[
                Document(
                    page_content="Prompt engineering is the practice of designing model inputs.",
                    id="doc-1",
                    metadata={"source": "unit-test", "score": 0.91},
                )
            ]
        )

        docs = retriever.invoke("What is prompt engineering?")
        assert len(docs) == 1

        result = _build_chain().invoke({"question": "What is prompt engineering?"})
        assert result == "Paris"

        traces = _read_traces()
        assert len(traces) == 1
        assert traces[0]["rag"]["query"] == "What is prompt engineering?"
        assert len(traces[0]["rag"]["retrieved"]) == 1
        assert traces[0]["rag"]["retrieved"][0]["id"] == "doc-1"
        assert traces[0]["rag"]["retrieved"][0]["score"] == 0.91
    finally:
        disable_auto_instrument()
        os.chdir(old_cwd)
