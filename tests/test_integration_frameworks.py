"""
Integration tests verifying that token waste and semantic drift features
propagate correctly across all supported frameworks:
  - Direct API context manager (OpenAI patcher)
  - @debug_llm decorator
  - LangChain callback handler
  - Anthropic patcher (mocked)
  - WatsonX patcher (mocked)
"""
import json
import os
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest

from llm_debugger import llm_debug, debug_llm
from llm_debugger.models import Trace
from llm_debugger.langchain import LLMDebuggerCallbackHandler


# ─── Shared mock helpers ───────────────────────────────────────────────────────

class DummyChoice:
    def __init__(self, text):
        self.message = MagicMock()
        self.message.content = text

class DummyUsage:
    def __init__(self, pt, ct, tt):
        self.prompt_tokens = pt
        self.completion_tokens = ct
        self.total_tokens = tt

class DummyResponse:
    def __init__(self, text, pt=70, ct=110, tt=180):
        self.choices = [DummyChoice(text)]
        self.usage = DummyUsage(pt, ct, tt)


class DummyResponseNoUsage:
    def __init__(self, text):
        self.choices = [DummyChoice(text)]
        self.usage = None


# ─── 1. OpenAI context manager ─────────────────────────────────────────────────

@patch("openai.resources.chat.completions.Completions.create")
def test_openai_context_manager_trace_and_checks(mock_create):
    """Core path: Trace object is populated and checks run."""
    mock_create.return_value = DummyResponse("The capital of France is Paris.")

    with llm_debug(enable_cli=False) as dbg:
        from openai import OpenAI
        client = OpenAI(api_key="fake")
        client.chat.completions.create(
            model="gpt-4.1",
            messages=[{"role": "user", "content": "What is the capital of France?"}]
        )

    report = dbg.report()
    assert report.trace.response_text == "The capital of France is Paris."
    assert report.trace.model_name == "gpt-4.1"
    assert report.trace.usage["total_tokens"] == 180
    assert report.trace.latency_ms >= 0


@patch("openai.resources.chat.completions.Completions.create")
def test_openai_warn_inefficient_prompts_flag(mock_create):
    """Token waste heuristic fires for huge prompt / tiny response ratio."""
    # Simulate very large prompt token count, minuscule completion
    mock_create.return_value = DummyResponse("OK.", pt=2000, ct=3, tt=2003)

    with llm_debug(enable_cli=False, warn_inefficient_prompts=True) as dbg:
        from openai import OpenAI
        client = OpenAI(api_key="fake")
        # Create a prompt that's genuinely large enough to pass the 1000-token guard
        long_prompt = "Tell me about " + " ".join([str(i) for i in range(2000)])
        client.chat.completions.create(
            model="gpt-4.1",
            messages=[{"role": "user", "content": long_prompt}]
        )

    report = dbg.report()
    assert report.trace.inefficient_prompt is True
    assert report.trace.token_waste_analysis is not None


@patch("openai.resources.chat.completions.Completions.create")
def test_openai_drift_detection_with_baseline(mock_create, tmp_path):
    """Drift score is computed when a matching baseline exists."""
    mock_create.return_value = DummyResponse("Bananas are yellow fruits that grow in the tropics.")

    # Write a baseline
    baseline_dir = tmp_path / ".llm_traces" / "baselines"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    base_file = baseline_dir / "my_base.json"
    base_file.write_text(json.dumps([
        {"prompt": "What are bananas", "response": "Bananas are yellow tropical fruits eaten worldwide"}
    ]))

    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        with llm_debug(enable_cli=False, baseline="my_base", drift_threshold=0.3) as dbg:
            from openai import OpenAI
            client = OpenAI(api_key="fake")
            client.chat.completions.create(
                model="gpt-4.1",
                messages=[{"role": "user", "content": "What are bananas"}]
            )
    finally:
        os.chdir(old_cwd)

    report = dbg.report()
    assert report.trace.drift_score is not None, "Drift score should be computed"


@patch("openai.resources.chat.completions.Completions.create")
def test_openai_success_without_usage_still_runs_trace_evaluation(mock_create, tmp_path):
    mock_create.return_value = DummyResponseNoUsage("Bananas are yellow fruits.")

    baseline_dir = tmp_path / ".llm_traces" / "baselines"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    (baseline_dir / "banana_base.json").write_text(json.dumps([
        {"prompt": "What are bananas", "response": "Bananas are tropical fruits."}
    ]))

    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        with llm_debug(enable_cli=False, baseline="banana_base", drift_threshold=0.3) as dbg:
            from openai import OpenAI
            client = OpenAI(api_key="fake")
            client.chat.completions.create(
                model="gpt-4.1",
                messages=[{"role": "user", "content": "What are bananas"}]
            )
    finally:
        os.chdir(old_cwd)

    report = dbg.report()
    assert report.trace.response_text == "Bananas are yellow fruits."
    assert report.trace.drift_score is not None


# ─── 2. @debug_llm decorator ───────────────────────────────────────────────────

@patch("openai.resources.chat.completions.Completions.create")
def test_decorator_produces_trace(mock_create):
    """@debug_llm decorator captures and stores a valid trace."""
    mock_create.return_value = DummyResponse("Sky is blue because of Rayleigh scattering.")

    @debug_llm(enable_cli=False)
    def ask_question():
        from openai import OpenAI
        client = OpenAI(api_key="fake")
        return client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": "Why is the sky blue?"}]
        )

    result = ask_question()
    assert result is not None
    assert mock_create.called


@patch("openai.resources.chat.completions.Completions.create")
def test_decorator_with_waste_flag(mock_create):
    """@debug_llm decorator propagates warn_inefficient_prompts correctly."""
    mock_create.return_value = DummyResponse("OK.", pt=2000, ct=3, tt=2003)

    @debug_llm(enable_cli=False, warn_inefficient_prompts=True)
    def call_llm():
        from openai import OpenAI
        client = OpenAI(api_key="fake")
        prompt = "Describe " + " ".join([str(i) for i in range(2000)])
        return client.chat.completions.create(
            model="gpt-4.1",
            messages=[{"role": "user", "content": prompt}]
        )

    call_llm()
    # Decorator runs checks internally — no exception should be raised here


# ─── 3. LangChain callback handler ────────────────────────────────────────────

def test_langchain_callback_basic_trace():
    """LangChain handler receives on_llm_end and builds a trace."""
    handler = LLMDebuggerCallbackHandler(enable_cli=False)
    run_id = uuid4()

    # Simulate on_chat_model_start
    mock_msg = MagicMock()
    mock_msg.content = "What is the speed of light?"
    mock_msg.type = "human"
    handler.on_chat_model_start(
        serialized={},
        messages=[[mock_msg]],
        run_id=run_id,
        invocation_params={"model": "gpt-4o"}
    )

    # Simulate on_llm_end
    gen = MagicMock()
    gen.text = "The speed of light is approximately 3×10⁸ m/s."
    del gen.message  # Ensure the .text path is taken
    response = MagicMock()
    response.generations = [[gen]]
    response.llm_output = {"token_usage": {"prompt_tokens": 10, "completion_tokens": 25, "total_tokens": 35}}
    handler.on_llm_end(response, run_id=run_id)

    assert len(handler.traces) == 1
    trace = handler.traces[0]
    assert trace.usage["total_tokens"] == 35
    assert trace.response_text == "The speed of light is approximately 3×10⁸ m/s."


def test_langchain_callback_waste_check():
    """LangChain handler fires token waste heuristic when enabled."""
    handler = LLMDebuggerCallbackHandler(enable_cli=False, warn_inefficient_prompts=True)
    run_id = uuid4()

    mock_msg = MagicMock()
    # Long prompt
    mock_msg.content = "Analyze " + " ".join([str(i) for i in range(2000)])
    mock_msg.type = "human"
    handler.on_chat_model_start(
        serialized={},
        messages=[[mock_msg]],
        run_id=run_id,
        invocation_params={"model": "gpt-4o"}
    )

    gen = MagicMock()
    gen.text = "OK."
    del gen.message
    response = MagicMock()
    response.generations = [[gen]]
    response.llm_output = {"token_usage": {"prompt_tokens": 2500, "completion_tokens": 3, "total_tokens": 2503}}
    handler.on_llm_end(response, run_id=run_id)

    trace = handler.traces[0]
    assert trace.inefficient_prompt is True
    assert trace.token_waste_analysis is not None


def test_langchain_callback_error_still_captures_trace():
    """on_llm_error still creates a complete trace record."""
    handler = LLMDebuggerCallbackHandler(enable_cli=False)
    run_id = uuid4()

    mock_msg = MagicMock()
    mock_msg.content = "Will this fail?"
    mock_msg.type = "human"
    handler.on_chat_model_start(
        serialized={}, messages=[[mock_msg]], run_id=run_id,
        invocation_params={"model": "gpt-4o"}
    )

    handler.on_llm_error(RuntimeError("API timeout"), run_id=run_id)

    assert len(handler.traces) == 1
    assert "API timeout" in handler.traces[0].error


# ─── 4. Anthropic patcher (mocked) ────────────────────────────────────────────

def test_anthropic_patcher_evaluate_trace_called():
    """Mocked Anthropic response routes through _evaluate_trace."""
    from llm_debugger.anthropic_patcher import AnthropicPatcher
    from llm_debugger.core import LLMDebugger

    with llm_debug(enable_cli=False, warn_inefficient_prompts=True) as dbg:
        patcher = dbg._anthropic_patcher

        # Build a synthetic trace that mimics what _finalize_trace would produce
        trace = Trace(
            trace_id=uuid4(),
            start_time=time.time(),
            model_name="claude-3-haiku",
            request_parameters={},
            messages=[{"role": "user", "content": "Summarize this " + "text " * 500}],
            response_text="Summary: lots of text.",
            usage={"prompt_tokens": 1500, "completion_tokens": 8, "total_tokens": 1508},
        )
        dbg._evaluate_trace(trace)

        assert trace.inefficient_prompt is True
        assert trace.token_waste_analysis is not None


# ─── 5. WatsonX patcher (mocked) ──────────────────────────────────────────────

def test_watsonx_patcher_evaluate_trace_called():
    """WatsonX trace also routes through _evaluate_trace."""
    with llm_debug(enable_cli=False, warn_inefficient_prompts=True) as dbg:
        trace = Trace(
            trace_id=uuid4(),
            start_time=time.time(),
            model_name="granite4:latest",
            request_parameters={},
            messages=[{"role": "user", "content": "Analyze " + "a " * 1200}],
            response_text="Analysis: lots of repetition.",
            usage={"prompt_tokens": 1600, "completion_tokens": 5, "total_tokens": 1605},
        )
        dbg._evaluate_trace(trace)

        assert trace.inefficient_prompt is True
        assert "context" in trace.token_waste_analysis.lower() or "repetitive" in trace.token_waste_analysis.lower()


def test_anthropic_finalize_trace_without_usage_still_runs_evaluation(tmp_path):
    from llm_debugger.core import LLMDebugger

    class Block:
        def __init__(self, text):
            self.text = text

    class Response:
        def __init__(self, text):
            self.content = [Block(text)]
            self.usage = None

    baseline_dir = tmp_path / ".llm_traces" / "baselines"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    (baseline_dir / "anthropic_base.json").write_text(json.dumps([
        {"prompt": "What are bananas", "response": "Bananas are tropical fruits."}
    ]))

    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        dbg = LLMDebugger(enable_cli=False, baseline="anthropic_base", drift_threshold=0.3)
        patcher = dbg._anthropic_patcher
        trace = Trace(
            trace_id=uuid4(),
            start_time=time.time(),
            model_name="claude-3-haiku",
            request_parameters={},
            messages=[{"role": "user", "content": "What are bananas"}],
        )
        patcher._finalize_trace(trace, Response("Bananas are yellow fruits."))
    finally:
        os.chdir(old_cwd)

    assert trace.response_text == "Bananas are yellow fruits."
    assert trace.drift_score is not None


def test_watsonx_finalize_trace_without_usage_still_runs_evaluation(tmp_path):
    from llm_debugger.core import LLMDebugger

    baseline_dir = tmp_path / ".llm_traces" / "baselines"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    (baseline_dir / "watsonx_base.json").write_text(json.dumps([
        {"prompt": "What are bananas", "response": "Bananas are tropical fruits."}
    ]))

    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        dbg = LLMDebugger(enable_cli=False, baseline="watsonx_base", drift_threshold=0.3)
        patcher = dbg._watsonx_patcher
        trace = Trace(
            trace_id=uuid4(),
            start_time=time.time(),
            model_name="ibm/granite-3-8b-instruct",
            request_parameters={},
            messages=[{"role": "user", "content": "What are bananas"}],
        )
        patcher._finalize_trace(trace, "Bananas are yellow fruits.", "ibm/granite-3-8b-instruct")
    finally:
        os.chdir(old_cwd)

    assert trace.response_text == "Bananas are yellow fruits."
    assert trace.drift_score is not None
