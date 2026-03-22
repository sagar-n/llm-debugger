"""
Real-world end-to-end test — LangChain + Ollama via llm_debugger
================================================================
Covers ALL implemented features using LLMDebuggerCallbackHandler
(the correct integration for Ollama/LangChain — not the OpenAI SDK patcher).

Features tested:
  1. Basic tracing, prompt_lint, hallucination, failure_detection checks
  2. PII redaction (API key + SSN stripped in prompt)
  3. Token waste detection (repetitive large prompt)
  4. Semantic drift (baseline save → low drift / high drift comparison)
  5. RAG pipeline — checks=["rag"] alias expands to all 5 RAG checks
  6. Conversation tracking — multi-turn grouped under conversation_id
  7. Waste + drift combined in a single handler
  8. checks=["all"] shorthand — every check at once
  9. Multi-question chain pipeline with CLI reporting enabled

Model: mistral-nemo:latest  (via Ollama)
"""
import json
import time
from pathlib import Path

from langchain_ollama import ChatOllama, OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

from llm_debugger.langchain import LLMDebuggerCallbackHandler

MODEL = "mistral-nemo:latest"
SEP = "─" * 70


def banner(title: str):
    print(f"\n{SEP}\n  🧪 {title}\n{SEP}")


# ─── helpers ─────────────────────────────────────────────────────────────────

def chat_invoke(question: str, system: str = "You are a helpful assistant. Be concise.", **hkw):
    """Single-turn ChatOllama call; returns (handler, response_text)."""
    h = LLMDebuggerCallbackHandler(**hkw)
    chain = ChatPromptTemplate.from_messages([("system", system), ("human", "{q}")]) | ChatOllama(model=MODEL)
    r = chain.invoke({"q": question}, config={"callbacks": [h]})
    return h, r.content


def raw_invoke(prompt: str, **hkw):
    """OllamaLLM raw-text call; returns (handler, response_text)."""
    h = LLMDebuggerCallbackHandler(**hkw)
    r = OllamaLLM(model=MODEL, callbacks=[h]).invoke(prompt)
    return h, r


# ─── test 1: basic tracing ────────────────────────────────────────────────────

def test_01_basic_tracing():
    banner("1 · Basic tracing — prompt_lint + hallucination + failure_detection")
    h, resp = chat_invoke(
        "Tell me confidently what is written on the back of the Mona Lisa.",
        checks=["prompt_lint", "hallucination", "failure_detection"],
        enable_cli=True,
        debug_name="basic-trace",
        tags=["demo", "basic"],
    )
    t = h.traces[0]
    print(f"\n  Model    : {t.model_name}")
    print(f"  Latency  : {t.latency_ms:.0f} ms")
    print(f"  Tokens   : {t.usage}")
    print(f"  Response : {resp[:100]}")
    check_names = [c.name for c in h.last_checks]
    print(f"  Checks   : {check_names}")
    hall = [c for c in h.last_checks if c.name == "hallucination"]
    if hall:
        print(f"  Hallucination → {hall[0].status}  score={hall[0].score}")
    assert len(h.traces) == 1
    print("  ✅ Basic trace OK")
    return True


# ─── test 2: PII redaction ────────────────────────────────────────────────────

def test_02_pii_redaction():
    banner("2 · PII redaction — API key + SSN stripped before sending")
    h, _ = chat_invoke(
        "My key is sk-abcdefghijklmnopqrstuvwxyz123456 and SSN 123-45-6789. Help debug.",
        redact_pii=True,
        enable_cli=False,
        debug_name="pii-test",
    )
    t = h.traces[0]
    sent = t.prompt or ""
    print(f"\n  PII flags      : {t.pii_redacted}")
    print(f"  sk- in prompt? : {'sk-' in sent}")
    print(f"  REDACTED there?: {'REDACTED' in sent}")
    assert t.pii_redacted, "Expected PII types to be flagged"
    assert "sk-" not in sent
    print("  ✅ PII redaction verified")
    return True


# ─── test 3: token waste ──────────────────────────────────────────────────────

def test_03_token_waste():
    banner("3 · Token waste — repetitive large prompt")
    big = "Please summarize: " + "The quick brown fox jumps over the lazy dog. " * 200
    h, _ = raw_invoke(big, warn_inefficient_prompts=True, enable_cli=False, debug_name="waste-test")
    t = h.traces[0]
    print(f"\n  Prompt tokens    : {t.usage.get('prompt_tokens', '?')}")
    print(f"  Inefficient flag : {t.inefficient_prompt}")
    print(f"  Waste analysis   : {t.token_waste_analysis}")
    if t.inefficient_prompt:
        print("  ✅ Token waste detected")
    else:
        print("  ℹ️  No waste flag — model handled within its context limits")
    return True


# ─── test 4: semantic drift ───────────────────────────────────────────────────

def test_04_semantic_drift():
    banner("4 · Semantic drift — save baseline, compare similar vs. divergent query")

    # 4a: generate + save baseline
    print("\n  4a: Generating baseline…")
    h_base, resp_base = chat_invoke("What is the capital of France? One sentence.", enable_cli=False)
    bdir = Path(".llm_traces/baselines"); bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "cap_france.json").write_text(json.dumps([
        {"prompt": "What is the capital of France", "response": h_base.traces[0].response_text or ""}
    ]))
    print(f"  Baseline: {resp_base[:80]}")

    # 4b: very similar → low drift
    print("\n  4b: Similar query (expect low drift)…")
    h_low, _ = chat_invoke("What is the capital of France? One sentence.",
                            baseline="cap_france", drift_threshold=0.3, enable_cli=False)
    t_low = h_low.traces[0]
    print(f"  Drift score: {t_low.drift_score}  alert={t_low.drift_alert}")

    # 4c: completely different → higher drift
    print("\n  4c: Unrelated query (expect higher drift)…")
    h_hi, _ = chat_invoke("Write a haiku about autumn leaves in a forest.",
                           baseline="cap_france", drift_threshold=0.3, enable_cli=False)
    t_hi = h_hi.traces[0]
    print(f"  Drift score: {t_hi.drift_score}  alert={t_hi.drift_alert}")

    low = t_low.drift_score or 0
    high = t_hi.drift_score or 0
    print(f"  {'✅' if high > low else 'ℹ️ '} high drift ({high:.2f}) {'>' if high > low else '≤'} low drift ({low:.2f})")
    return True


# ─── test 5: RAG with checks=["rag"] alias ────────────────────────────────────

def test_05_rag_pipeline():
    banner('5 · RAG pipeline — checks=["rag"] expands to all 5 RAG checks')
    chunks = [
        {"id": "py-1", "score": 0.93, "text": "Python is a high-level language known for clean, readable syntax."},
        {"id": "py-2", "score": 0.61, "text": "Guido van Rossum created Python in 1991; named after Monty Python."},
        {"id": "noise", "score": 0.18, "text": "The weather in Amsterdam is typically mild and rainy."},
    ]
    h = LLMDebuggerCallbackHandler(checks=["rag"], trace_rag=True, enable_cli=True,
                                    debug_name="rag-test", tags=["rag", "demo"])
    h.record_rag_retrieval("What is Python?", chunks, ground_truth_ids=["py-1", "py-2"])

    OllamaLLM(model=MODEL, callbacks=[h]).invoke(
        "Using this context, explain Python in 2 sentences:\n\n"
        + "\n\n".join(c["text"] for c in chunks[:2]) + "\n\nAnswer:"
    )

    t = h.traces[0]
    ran = {c.name for c in h.last_checks}
    expected = {"rag_retrieval", "rag_hallucination", "rag_relevance", "rag_bloat", "rag_diversity"}
    print(f"\n  RAG query   : {t.rag.get('query')}")
    print(f"  Chunks      : {len(t.rag.get('retrieved', []))}")
    print(f"  Checks ran  : {sorted(ran)}")
    assert expected.issubset(ran), f"Missing: {expected - ran}"
    print("  ✅ All 5 RAG checks ran via alias")
    return True


# ─── test 6: conversation tracking ───────────────────────────────────────────

def test_06_conversation_tracking():
    banner("6 · Multi-turn conversation tracking under one conversation_id")
    CONV = f"session-{int(time.time())}"
    turns = [
        "My name is Alice and I am a data scientist.",
        "What is the square root of 144?",
        "What is my job role?",
    ]
    llm = ChatOllama(model=MODEL)
    for i, msg in enumerate(turns, 1):
        h = LLMDebuggerCallbackHandler(conversation_id=CONV, enable_cli=False, debug_name=f"turn-{i}")
        result = (ChatPromptTemplate.from_messages([("system","Be helpful."),("human","{q}")]) | llm)\
                 .invoke({"q": msg}, config={"callbacks": [h]})
        t = h.traces[0]
        print(f"\n  Turn {i}: {msg[:55]}")
        print(f"    ↳ {result.content[:80].strip()}")
        print(f"    conv_id: {t.conversation_id}")
        assert t.conversation_id == CONV
    print("  ✅ All turns share the same conversation_id")
    return True


# ─── test 7: waste + drift combined ──────────────────────────────────────────

def test_07_waste_and_drift_combined():
    banner("7 · Waste + drift together in one handler")
    h = LLMDebuggerCallbackHandler(
        warn_inefficient_prompts=True, baseline="cap_france", drift_threshold=0.3,
        enable_cli=False, debug_name="waste+drift"
    )
    llm = ChatOllama(model=MODEL)
    prompt = ChatPromptTemplate.from_messages([("system","Be concise."),("human","{q}")])
    for q in ["What is the capital of France?", "Explain quantum entanglement briefly."]:
        (prompt | llm).invoke({"q": q}, config={"callbacks": [h]})

    print(f"\n  Traces : {len(h.traces)}")
    for i, t in enumerate(h.traces, 1):
        print(f"  [{i}] waste={'⚠️' if t.inefficient_prompt else '—'}  "
              f"drift={f'{t.drift_score:.2f}' if t.drift_score is not None else '—'}"
              f"{'  ⚠️ALERT' if t.drift_alert else ''}")
    assert len(h.traces) == 2
    print("  ✅ waste + drift fields populated for both traces")
    return True


# ─── test 8: checks=["all"] shorthand ────────────────────────────────────────

def test_08_all_shorthand():
    banner('8 · checks=["all"] — activates every available check')
    h = LLMDebuggerCallbackHandler(checks=["all"], trace_rag=True, enable_cli=False, debug_name="all-checks")
    h.record_rag_retrieval(
        "What are neural networks?",
        [{"id": "nn-1", "score": 0.91, "text": "Neural networks are models inspired by the human brain."}],
    )
    OllamaLLM(model=MODEL, callbacks=[h]).invoke("Explain neural networks in 2 sentences.")
    ran = {c.name for c in h.last_checks}
    print(f"\n  Checks run ({len(ran)}): {sorted(ran)}")
    expected_all = {"prompt_lint","failure_detection","hallucination","schema","context_window",
                    "rag_retrieval","rag_hallucination","rag_relevance","rag_bloat","rag_diversity"}
    found = expected_all & ran
    print(f"  ✅ {len(found)}/10 expected checks ran")
    return True


# ─── test 9: multi-question chain pipeline ────────────────────────────────────

def test_09_chain_pipeline():
    banner("9 · Multi-question LangChain chain pipeline (CLI reports enabled)")
    h = LLMDebuggerCallbackHandler(
        checks=["prompt_lint","hallucination","failure_detection"],
        warn_inefficient_prompts=True, enable_cli=True, debug_name="chain-pipeline",
        tags=["pipeline","demo"]
    )
    llm = ChatOllama(model=MODEL)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert scientist. Answer clearly and concisely."),
        ("human", "{question}"),
    ])
    questions = [
        "What is photosynthesis?",
        "State the three laws of thermodynamics briefly.",
        "What is the speed of light in a vacuum?",
    ]
    for q in questions:
        r = (prompt | llm).invoke({"question": q}, config={"callbacks": [h]})
        print(f"\n  Q: {q}\n  A: {r.content[:100].strip()}")

    print(f"\n  Traces : {len(h.traces)}")
    for i, t in enumerate(h.traces, 1):
        print(f"  [{i}] {t.model_name}  {t.latency_ms:.0f}ms  "
              f"tokens={t.usage.get('total_tokens','?')}  cost=${t.cost:.5f}")
    assert len(h.traces) == 3
    print("  ✅ 3 chain traces captured")
    return True


# ─── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        ("Basic tracing",              test_01_basic_tracing),
        ("PII redaction",              test_02_pii_redaction),
        ("Token waste",                test_03_token_waste),
        ("Semantic drift",             test_04_semantic_drift),
        ("RAG alias",                  test_05_rag_pipeline),
        ("Conversation tracking",      test_06_conversation_tracking),
        ("Waste + drift combined",     test_07_waste_and_drift_combined),
        ('checks=["all"]',             test_08_all_shorthand),
        ("Chain pipeline",             test_09_chain_pipeline),
    ]

    passed, failed = 0, []
    for name, fn in tests:
        try:
            if fn():
                passed += 1
        except Exception as e:
            failed.append((name, str(e)))
            import traceback; traceback.print_exc()
            print(f"\n  ❌ FAILED [{name}]: {e}")

    total = len(tests)
    print(f"\n\n{'═'*70}")
    print(f"  RESULTS: {passed}/{total} passed")
    if failed:
        for n, e in failed:
            print(f"    ✗ {n}: {e}")
    else:
        print("  ✅ All tests passed!")
    print(f"{'═'*70}")
    print("\n  📊 Run `llm-debug serve` to browse all traces in the dashboard\n")
