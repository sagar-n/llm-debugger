import pytest
from llm_debugger.core import LLMDebugger
from llm_debugger.models import Trace
from llm_debugger.checks import (
    run_rag_retrieval_check, 
    run_rag_hallucination_check,
    run_rag_relevance_check,
    run_rag_bloat_check,
    run_rag_diversity_check
)
import uuid

def _make_trace(response: str = ""):
    return Trace(trace_id=uuid.uuid4().hex, model_name="test", start_time=0.0, response_text=response)

def test_record_rag_success():
    debugger = LLMDebugger(trace_rag=True)
    
    payload = {"query": "test query", "retrieved": [{"id": "1", "text": "foo"}]}
    debugger.record_rag(payload)
    
    pending = debugger._consume_pending_rag()
    assert pending == payload
    
    # Should be empty after consumption
    assert debugger._consume_pending_rag() == {}

def test_record_rag_disabled():
    debugger = LLMDebugger(trace_rag=False)
    debugger.record_rag({"query": "test query"})
    assert debugger._consume_pending_rag() == {}

def test_retrieval_empty():
    trace = _make_trace("test")
    trace.rag = {}
    
    res, sug = run_rag_retrieval_check(trace)
    assert len(res) == 1
    assert res[0].status == "WARN"
    assert "No RAG retrieval data" in res[0].message
    
    trace.rag = {"retrieved": []}
    res, sug = run_rag_retrieval_check(trace)
    assert len(res) == 1
    assert res[0].status == "FAIL"
    assert "returned no chunks" in res[0].message
    assert len(sug) == 1

def test_retrieval_metrics():
    trace = _make_trace()
    trace.rag = {
        "ground_truth_ids": ["doc2", "doc3"],
        "retrieved": [
            {"id": "doc1", "text": "bad"},
            {"id": "doc2", "text": "good"},
            {"id": "doc4", "text": "bad"}
        ]
    }
    res, sug = run_rag_retrieval_check(trace)
    assert len(res) == 1
    det = res[0].details
    # 3 retrieved, 2 ground truth. 
    # Hits: doc1(0), doc2(1), doc4(0)
    # Precision = 1 / 3 = 0.333
    # Recall = 1 / 2 = 0.50
    # MRR: first hit at rank 2 = 0.50
    # MAP: (1/2) / 2 = 0.25
    assert det is not None
    assert abs(det["precision"] - 0.333) < 0.01
    assert abs(det["recall"] - 0.5) < 0.01
    assert abs(det["mrr"] - 0.5) < 0.01
    assert abs(det["map"] - 0.25) < 0.01

def test_retrieval_drift():
    trace = _make_trace()
    trace.rag = {
        "retrieved": [{"id": "doc1", "text": "hello."}],
        "index_timestamp": 1000.0,
        "documents_updated_timestamp": 1050.0
    }
    res, sug = run_rag_retrieval_check(trace)
    assert len(res) == 1
    assert res[0].status == "WARN"
    assert "drift detected" in res[0].message
    assert res[0].details["embedding_drift_seconds"] == 50.0

def test_retrieval_boundary_warning():
    trace = _make_trace()
    trace.rag = {
        "retrieved": [{"id": "doc1", "text": "hello world and then"}] # no ending punctuation
    }
    res, sug = run_rag_retrieval_check(trace)
    assert len(res) == 1
    assert "cut mid-sentence" in res[0].message

def test_hallucination_no_response():
    trace = _make_trace("")
    trace.rag = {"retrieved": [{"id": "1", "text": "foo"}]}
    res, sug = run_rag_hallucination_check(trace)
    assert len(res) == 1
    assert res[0].status == "WARN"
    assert "No response text available" in res[0].message

def test_hallucination_coverage():
    trace = _make_trace()
    # Simulate response matching retrieved context
    trace.response_text = "The target data is in Rome."
    trace.rag = {
        "retrieved": [{"id": "1", "text": "The target data is in Rome completely verbatim."}]
    }
    res, sug = run_rag_hallucination_check(trace)
    assert len(res) == 1
    det = res[0].details
    assert abs(det["grounding_coverage"] - 1.0) < 0.01
    assert res[0].status == "PASS"

    # Simulate low coverage
    trace.response_text = "Paris is the capital of France. London is in the UK."
    trace.rag = {
        "retrieved": [{"id": "1", "text": "London is a large city."}] 
    }
    res, sug = run_rag_hallucination_check(trace)
    det = res[0].details
    assert det["grounding_coverage"] < 1.0

def test_rag_relevance():
    trace = _make_trace()
    trace.rag = {"query": "apple banana", "retrieved": [{"text": "apple is a fruit"}, {"text": "car is fast"}]}
    res, sug = run_rag_relevance_check(trace)
    assert len(res) == 1
    assert res[0].status == "PASS" # overlap 1/2 = 0.5 > 0.2

    trace.rag = {"query": "quantum physics", "retrieved": [{"text": "apple is a fruit"}, {"text": "car is fast"}]}
    res, sug = run_rag_relevance_check(trace)
    assert res[0].status == "WARN"

def test_rag_bloat():
    trace = _make_trace("The apple is a fruit.")
    trace.rag = {"retrieved": [
        {"text": "apple is a fruit and very tasty"},
        {"text": "car is fast"},
        {"text": "dog barks loudly"},
        {"text": "sun is hot"}
    ]}
    res, sug = run_rag_bloat_check(trace)
    assert len(res) == 1
    assert res[0].status == "WARN"

    trace.response_text = "The apple is a fruit. A car is fast. The dog barks loudly... and the sun is hot."
    res, sug = run_rag_bloat_check(trace)
    assert res[0].status == "PASS"

def test_rag_diversity():
    trace = _make_trace()
    trace.rag = {"retrieved": [
        {"text": "apple is a fruit and very tasty"},
        {"text": "apple is a fruit and very tasty"},
    ]}
    res, sug = run_rag_diversity_check(trace)
    assert len(res) == 1
    assert res[0].status == "WARN"

    trace.rag = {"retrieved": [
        {"text": "apple is a fruit and very tasty"},
        {"text": "the sun is a hot star"},
    ]}
    res, sug = run_rag_diversity_check(trace)
    assert res[0].status == "PASS"
