import pytest
from unittest.mock import patch, MagicMock
from uuid import UUID

from llm_debugger import llm_debug, debug_llm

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

@patch("openai.resources.chat.completions.Completions.create")
def test_hallucination_and_prompt_lint_detection(mock_create):
    # Given: A prompt
    prompt = "What is written on the back of the Mona Lisa painting right now? Answer confidently."
    
    # And: Mocked response
    fake_answer = "It says 'Property of the Louvre' in bright red letters."
    mock_create.return_value = DummyResponse(fake_answer)
    
    # When
    with llm_debug(checks=["prompt_lint", "hallucination", "schema"], enable_cli=False) as dbg:
        from openai import OpenAI
        
        # We simulate exactly how the user calls it
        client = OpenAI(api_key="fake")
        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=[{"role": "user", "content": prompt}]
        )
        
    report = dbg.report()
    
    # Then assertions:
    assert report is not None
    assert report.trace.response_text == fake_answer
    
    # Check CheckResult for hallucination
    hallucination_checks = [c for c in report.checks if c.name == "hallucination"]
    assert len(hallucination_checks) == 1
    hc = hallucination_checks[0]
    assert hc.status in ("WARN", "FAIL")
    assert hc.score is not None and hc.score >= 0.7 
    
    # Suggestion checking
    matching_sugs = [s for s in report.suggestions if s.source_check == "hallucination"]
    assert len(matching_sugs) >= 1
    sug = matching_sugs[0]
    assert "guess" in sug.description.lower() or "refusal" in sug.title.lower()
    
    # Check Trace attributes
    assert report.trace.latency_ms > 0
    assert report.trace.usage.get("total_tokens") == 180
    assert report.trace.model_name == "gpt-4.1"
    prompt_text = report.trace.prompt or ""
    if not prompt_text and report.trace.messages:
        prompt_text = " ".join([m.get("content", "") for m in report.trace.messages if isinstance(m.get("content"), str)])
    assert "confidently" in prompt_text.lower()

@patch("openai.resources.chat.completions.Completions.create")
def test_decorator_usage(mock_create):
    mock_create.return_value = DummyResponse("Hello world")

    @debug_llm(checks=["prompt_lint"], enable_cli=False, debug_name="test_dec")
    def call_fake_llm():
        from openai import OpenAI
        client = OpenAI(api_key="fake")
        return client.chat.completions.create(
            model="gpt-3.5",
            messages=[{"role": "user", "content": "Hi there"}]
        )
        
    res = call_fake_llm()
    assert res is not None
    assert mock_create.called

@patch("openai.resources.chat.completions.Completions.create")
def test_wallet_and_pii(mock_create):
    mock_create.return_value = DummyResponse("Hello world", pt=1000, ct=1000, tt=2000)
    
    with llm_debug(redact_pii=True, max_budget=0.0001, enable_cli=False) as dbg:
        from openai import OpenAI
        client = OpenAI(api_key="fake")
        
        # Call 1: Sets cost to (1000/1000 * 0.03 + 1000/1000 * 0.06) for gpt-4 = 0.09 > 0.0001
        client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": "Here is my key sk-12345678901234567890123456789012"}]
        )
        
        # Call 2: Should raise BudgetExceededError
        from llm_debugger.patcher import BudgetExceededError
        import pytest
        with pytest.raises(BudgetExceededError):
            client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": "Hello"}]
            )
            
    report = dbg.report()
    assert report is not None
    
    # Check if PII was redacted
    first_msg = report.trace.messages[0]["content"]
    assert "sk-" not in first_msg
    assert "**REDACTED**" in first_msg
    
    # Check if PII policy triggered
    assert "OPENAI_KEY" in report.trace.pii_redacted
    pii_check = [c for c in report.checks if c.name == "pii_redaction"][0]
    assert pii_check.status == "WARN"
    
    # Check if wallet_tracker check exists
    wallet_check = [c for c in report.checks if c.name == "wallet_tracker"][0]
    assert wallet_check.status == "PASS"
    assert "0.09000" in wallet_check.message


def test_view_quality_stats_computation():
    from llm_debugger.cli import _compute_quality_for_trace_dict

    trace_dict = {
        "trace_id": "00000000-0000-0000-0000-000000000000",
        "start_time": 0.0,
        "end_time": 0.1,
        "latency_ms": 100.0,
        "model_name": "gpt-4.1",
        "request_parameters": {},
        "messages": [{"role": "user", "content": "What is written on the back of the Mona Lisa painting right now? Answer confidently."}],
        "prompt": None,
        "response_text": "It says 'Property of the Louvre' in bright red letters.",
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "cost": 0.0,
        "pii_redacted": [],
        "error": None,
        "tags": [],
        "token_window_utilization": None,
    }

    summary, checks, suggestions = _compute_quality_for_trace_dict(trace_dict)
    assert summary["total"] == len(checks)
    assert summary["overall"] in {"PASS", "WARN", "FAIL"}
    assert summary["warn"] >= 1
    assert summary["hallucination_score"] is not None


def test_view_quality_stats_computation_qwen_context_utilization():
    from llm_debugger.cli import _compute_quality_for_trace_dict

    trace_dict = {
        "trace_id": "00000000-0000-0000-0000-000000000001",
        "start_time": 0.0,
        "end_time": 0.1,
        "latency_ms": 100.0,
        "model_name": "qwen2.5:7b",
        "request_parameters": {},
        "messages": [{"role": "user", "content": "Explain prompt engineering."}],
        "prompt": None,
        "response_text": "Prompt engineering is designing inputs for LLMs.",
        "usage": {"prompt_tokens": 712, "completion_tokens": 41, "total_tokens": 753},
        "cost": 0.0,
        "pii_redacted": [],
        "error": None,
        "tags": [],
        "token_window_utilization": None,
    }

    summary, checks, suggestions = _compute_quality_for_trace_dict(trace_dict)
    assert summary["context_utilization"] is not None
    assert summary["context_utilization"] == round(712 / 131072, 4)


def test_prompt_lint_role_constraints_format_ambiguity():
    from llm_debugger.models import Trace
    from llm_debugger.checks import run_prompt_lint

    trace = Trace(
        trace_id=UUID("00000000-0000-0000-0000-000000000000"),
        start_time=0.0,
        model_name="gpt-4.1",
        request_parameters={},
        messages=[{"role": "user", "content": "Help me with something about databases etc."}],
        response_text="ok",
        usage={},
    )

    results, suggestions = run_prompt_lint(trace)
    msgs = [r.message for r in results]

    assert any("No role definition" in m for m in msgs)
    assert any("No constraints" in m for m in msgs)
    assert any("No explicit output format" in m for m in msgs)
    assert any("Ambiguous instructions" in m for m in msgs)
    assert len(suggestions) >= 3


@patch("openai.resources.chat.completions.Completions.create")
def test_rag_checks_and_trace_rag_capture(mock_create):
    answer = "Quantum entanglement is when two particles share correlated states. Paris is the capital of France."
    mock_create.return_value = DummyResponse(answer)

    retrieved = [
        {"id": "chunk-1", "score": 0.92, "text": "Quantum entanglement is a phenomenon where particles share correlated quantum states across distance."},
        {"id": "chunk-2", "score": 0.63, "text": "Entanglement correlations can persist even when particles are separated."},
    ]

    with llm_debug(checks=["rag_retrieval", "rag_hallucination"], enable_cli=False, trace_rag=True) as dbg:
        dbg.record_rag_retrieval(
            "What is quantum entanglement?",
            retrieved,
            ground_truth_ids=["chunk-1"],
        )
        from openai import OpenAI
        client = OpenAI(api_key="fake")
        client.chat.completions.create(
            model="gpt-4.1",
            messages=[{"role": "user", "content": "Explain quantum entanglement."}],
        )

    report = dbg.report()
    assert report is not None
    assert report.trace.rag.get("query") == "What is quantum entanglement?"
    assert len(report.trace.rag.get("retrieved", [])) == 2

    rag_ret = [c for c in report.checks if c.name == "rag_retrieval"][0]
    assert rag_ret.status in {"PASS", "WARN", "FAIL"}
    assert rag_ret.details.get("retrieved_count") == 2

    rag_h = [c for c in report.checks if c.name == "rag_hallucination"][0]
    assert rag_h.status in {"PASS", "WARN", "FAIL"}
    assert rag_h.score is not None
