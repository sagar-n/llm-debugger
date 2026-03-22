# LLM Debugger — Pre-Publish Testing Guide

---

## 📦 Package Compatibility Matrix

### Installed & Tested (reference environment)

| Package | Installed | Minimum Required | Upper Bound | Notes |
|---|---|---|---|---|
| **langchain-core** | `1.2.20` | `0.1.0` | `<2.0.0` | `BaseCallbackHandler.on_chat_model_start` added in `0.1.0` |
| **langchain** | `1.2.12` | `0.1.0` | `<2.0.0` | Depends on langchain-core; not directly imported |
| **langgraph** | `1.1.3` | `0.2.0` | *(none)* | Uses langchain-core callbacks — compatible with `0.2.x`+ |
| **langchain-ollama** | `1.0.1` | `0.1.0` | *(none)* | `ChatOllama`, `OllamaLLM`; stable API since `0.1.0` |
| **langchain-community** | `0.4.1` | *(not required)* | — | Not a dependency; community models work via callbacks |
| **openai** | tested | `1.0.0` | *(none)* | Core patcher uses `openai.chat.completions.create` |
| **pydantic** | tested | `2.0.0` | *(none)* | `model_dump_json()` used throughout |
| **rich** | tested | `13.0.0` | *(none)* | CLI report tables |
| **Python** | — | `3.9` | — | Uses `dict | None` syntax, future annotations |

### What's actually imported from langchain-core

```python
from langchain_core.callbacks import BaseCallbackHandler   # ≥0.1.0
from langchain_core.outputs  import LLMResult              # ≥0.1.0
from langchain_core.messages import BaseMessage            # ≥0.1.0
```

All three have been stable since `langchain-core 0.1.0` (October 2023).  
The `generation_info` field on `ChatGeneration` (used for Ollama token/model extraction) has been present since `0.1.0`.

### Why `langchain-core <2.0.0`?

The v1→v2 boundary in Python packages commonly brings breaking API changes. The upper bound is a **safety guard** — remove it once v2 is released and tested.

### Install extras

```bash
# LangChain integration only
pip install "llm-debugger[langchain]"

# LangGraph support (includes langchain-core)
pip install "llm-debugger[langgraph]"

# LangChain + Ollama
pip install "llm-debugger[langchain-ollama]"

# Full (all extras)
pip install "llm-debugger[langchain,langgraph,langchain-ollama,test]"
```

### Known incompatible versions

| Package | Version | Reason |
|---|---|---|
| `langchain-core` | `<0.1.0` | `on_chat_model_start` does not exist on `BaseCallbackHandler` |
| `langchain-core` | `0.0.x` | Entirely different callback API |
| `pydantic` | `<2.0.0` | `model_dump_json()` not available |
| `openai` | `<1.0.0` | Old SDK — `client.chat.completions.create` doesn't exist |

---

> Run through every section below **before** publishing to PyPI.  
> Each section includes a code snippet and the expected output / behaviour to verify.

---

## 1. Installation Check

```bash
# From source (editable)
pip install -e ".[langchain,test]"

# Verify CLI is available
llm-debug --help
```

**Expected:** `llm-debug` shows `serve`, `traces`, `clear` sub-commands.

---

## 2. Core Context Manager

```python
from llm_debugger import llm_debug
import openai

client = openai.OpenAI()

with llm_debug(
    checks=["prompt_lint", "hallucination", "failure_detection"],
    debug_name="smoke-test",
) as dbg:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "What is 2+2?"}],
    )

report = dbg.report()
assert report is not None
assert report.trace.response_text is not None
assert len(report.checks) > 0
print("✅ Context manager works")
```

**Expected:** Rich CLI table printed, `report.trace.model_name` = `"gpt-4o-mini"`.

---

## 3. Decorator

```python
from llm_debugger import llm_debug
import openai

client = openai.OpenAI()

@llm_debug(checks=["hallucination"], debug_name="decorator-test")
def ask(question: str):
    return client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": question}],
    )

ask("What is the boiling point of water?")
print("✅ Decorator works")
```

**Expected:** Report auto-printed after function returns.

---

## 4. LangChain + Ollama Integration

> Requires `ollama serve` and a local model pulled (e.g. `ollama pull mistral-nemo`)

### 4a. Zero-code auto instrumentation

```python
import llm_debugger as dbg
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

dbg.auto_instrument(
    enable_cli=True,
    checks=["prompt_lint", "hallucination"],
    debug_name="langchain-auto-test",
    tags=["test", "ollama"],
)

chain = (
    ChatPromptTemplate.from_messages([("system", "Be concise."), ("human", "{q}")])
    | ChatOllama(model="mistral-nemo:latest")
)
chain.invoke({"q": "What is Python?"})

print("✅ LangChain auto_instrument works")
```

**Expected:** Rich report prints without manually passing `config={"callbacks": [...]}`. The saved trace should include `tags=["test", "ollama"]`.

### 4b. Manual callback integration

```python
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from llm_debugger.langchain import LLMDebuggerCallbackHandler

h = LLMDebuggerCallbackHandler(
    checks=["prompt_lint", "hallucination"],
    enable_cli=True,
    debug_name="langchain-test",
    tags=["test"],
)

chain = (
    ChatPromptTemplate.from_messages([("system", "Be concise."), ("human", "{q}")])
    | ChatOllama(model="mistral-nemo:latest")
)
chain.invoke({"q": "What is Python?"}, config={"callbacks": [h]})

t = h.traces[0]
assert t.model_name == "mistral-nemo:latest",  f"Got: {t.model_name}"
assert t.usage.get("total_tokens", 0) > 0,     f"Tokens missing: {t.usage}"
assert t.latency_ms > 0
print(f"✅ LangChain: model={t.model_name}, tokens={t.usage['total_tokens']}, latency={t.latency_ms:.0f}ms")
```

**Expected:** `model_name = "mistral-nemo:latest"`, token counts populated, rich table printed.

---

## 5. PII Redaction

```python
from llm_debugger.langchain import LLMDebuggerCallbackHandler
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

h = LLMDebuggerCallbackHandler(redact_pii=True, enable_cli=False)
chain = ChatPromptTemplate.from_messages([("human", "{q}")]) | ChatOllama(model="mistral-nemo:latest")
chain.invoke(
    {"q": "My API key is sk-abcdefghijklmnopqrstuvwxyz123456 and SSN 123-45-6789"},
    config={"callbacks": [h]},
)

t = h.traces[0]
assert "sk-" not in (t.prompt or ""),  "API key not redacted!"
assert t.pii_redacted,                 "PII flags empty!"
print(f"✅ PII redacted: {t.pii_redacted}")
```

**Expected:** `pii_redacted = ['OPENAI_KEY', 'SSN']`, original key not in stored prompt.

---

## 6. Token Waste Detection

```python
from llm_debugger.langchain import LLMDebuggerCallbackHandler
from langchain_ollama import OllamaLLM

h = LLMDebuggerCallbackHandler(warn_inefficient_prompts=True, enable_cli=False)
big_prompt = "Summarize: " + "The quick brown fox jumps over the lazy dog. " * 200
OllamaLLM(model="mistral-nemo:latest", callbacks=[h]).invoke(big_prompt)

t = h.traces[0]
print(f"  Waste flag : {t.inefficient_prompt}")
print(f"  Analysis   : {t.token_waste_analysis}")
# May or may not flag depending on model context window — both outcomes are valid
print("✅ Token waste check ran")
```

**Expected:** `token_waste_analysis` is either a warning string or `None`. No crash.

---

## 7. Semantic Drift

```python
import json
from pathlib import Path
from llm_debugger.langchain import LLMDebuggerCallbackHandler
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# 7a: Save a baseline
h0 = LLMDebuggerCallbackHandler(enable_cli=False)
chain = ChatPromptTemplate.from_messages([("human", "{q}")]) | ChatOllama(model="mistral-nemo:latest")
chain.invoke({"q": "What is the capital of France?"}, config={"callbacks": [h0]})
baseline_resp = h0.traces[0].response_text

bdir = Path(".llm_traces/baselines"); bdir.mkdir(parents=True, exist_ok=True)
(bdir / "france_test.json").write_text(json.dumps([
    {"prompt": "What is the capital of France", "response": baseline_resp}
]))

# 7b: Similar query → low drift
h1 = LLMDebuggerCallbackHandler(baseline="france_test", drift_threshold=0.3, enable_cli=False)
chain.invoke({"q": "What is the capital of France?"}, config={"callbacks": [h1]})
low = h1.traces[0].drift_score

# 7c: Unrelated query → high drift
h2 = LLMDebuggerCallbackHandler(baseline="france_test", drift_threshold=0.3, enable_cli=False)
chain.invoke({"q": "Write a haiku about the ocean."}, config={"callbacks": [h2]})
high = h2.traces[0].drift_score

assert low is not None and high is not None, "Drift scores are None!"
assert high > low, f"Expected high drift ({high}) > low drift ({low})"
print(f"✅ Drift: similar={low:.2f}, divergent={high:.2f}")
```

**Expected:** `high > low`, both non-None. Typical values: `similar ~0.4–0.6`, `divergent ~0.8–1.0`.

---

## 8. RAG Checks — Alias & All 5 Checks

```python
from llm_debugger.langchain import LLMDebuggerCallbackHandler
from langchain_ollama import OllamaLLM

chunks = [
    {"id": "doc-1", "score": 0.95, "text": "Python is a high-level, interpreted programming language."},
    {"id": "doc-2", "score": 0.60, "text": "Guido van Rossum created Python in 1991."},
    {"id": "noise", "score": 0.10, "text": "The weather in London is often cloudy."},
]

h = LLMDebuggerCallbackHandler(checks=["rag"], enable_cli=True, debug_name="rag-check")
h.record_rag_retrieval("What is Python?", chunks, ground_truth_ids=["doc-1", "doc-2"])
OllamaLLM(model="mistral-nemo:latest", callbacks=[h]).invoke(
    "Answer using this context:\n" + "\n".join(c["text"] for c in chunks[:2]) + "\n\nQ: What is Python?"
)

ran = {c.name for c in h.last_checks}
expected = {"rag_retrieval", "rag_hallucination", "rag_relevance", "rag_bloat", "rag_diversity"}
assert expected.issubset(ran), f"Missing checks: {expected - ran}"
print(f"✅ All 5 RAG checks ran: {sorted(ran)}")
```

**Expected:** All 5 RAG checks appear in the report table.

---

## 8b. Zero-code RAG retrieval capture

```python
import llm_debugger as dbg
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

class DummyRetriever(BaseRetriever):
    docs: list[Document]
    def _get_relevant_documents(self, query: str):
        return self.docs

dbg.auto_instrument(enable_cli=True, checks=["rag"], debug_name="rag-auto", tags=["rag"])

retriever = DummyRetriever(docs=[
    Document(page_content="Python is a programming language.", id="doc-1", metadata={"score": 0.95})
])

prompt = ChatPromptTemplate.from_messages([("human", "Answer the question: {q}")])
chain = prompt | ChatOllama(model="mistral-nemo:latest") | StrOutputParser()

docs = retriever.invoke("What is Python?")
chain.invoke({"q": "What is Python?"})

print(f"✅ Retrieved docs attached automatically: {len(docs)}")
```

**Expected:** The next LLM trace contains a non-empty `rag.retrieved` payload without calling `record_rag_retrieval()` manually.

---

## 9. Conversation Tracking

```python
import time
from llm_debugger.langchain import LLMDebuggerCallbackHandler
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

CONV_ID = f"test-session-{int(time.time())}"
llm = ChatOllama(model="mistral-nemo:latest")
prompt = ChatPromptTemplate.from_messages([("system", "Be helpful."), ("human", "{q}")])

traces = []
for i, q in enumerate(["My name is Bob.", "What is 3x7?", "What is my name?"], 1):
    h = LLMDebuggerCallbackHandler(conversation_id=CONV_ID, enable_cli=False)
    (prompt | llm).invoke({"q": q}, config={"callbacks": [h]})
    t = h.traces[0]
    assert t.conversation_id == CONV_ID
    traces.append(t)
    print(f"  Turn {i}: conv_id={t.conversation_id}")

print("✅ Conversation ID consistent across turns")
```

**Expected:** All 3 `conversation_id` values equal `CONV_ID`. Dashboard shows session- badge.

---

## 10. checks=["all"] Shorthand

```python
from llm_debugger.langchain import LLMDebuggerCallbackHandler
from langchain_ollama import OllamaLLM

h = LLMDebuggerCallbackHandler(checks=["all"], trace_rag=True, enable_cli=False)
h.record_rag_retrieval("What are LLMs?", [
    {"id": "llm-1", "score": 0.9, "text": "Large language models are deep learning systems trained on text."}
])
OllamaLLM(model="mistral-nemo:latest", callbacks=[h]).invoke("Explain LLMs briefly.")

ran = {c.name for c in h.last_checks}
print(f"  Checks ran ({len(ran)}): {sorted(ran)}")
# Expect at least: prompt_lint, hallucination, failure_detection, context_window + all 5 rag_*
assert len(ran) >= 6, f"Too few checks: {ran}"
print("✅ checks=[\"all\"] shorthand works")
```

**Expected:** At least 6 checks ran, including both base checks and RAG checks.

---

## 11. Budget / Wallet Protection (OpenAI only)

```python
from llm_debugger import llm_debug
from llm_debugger.core import BudgetExceededError
import openai

client = openai.OpenAI()

try:
    with llm_debug(max_budget=0.000001, debug_name="budget-test") as dbg:
        client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Hello"}],
        )
        # After first call, budget should be exceeded
        client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Hello again"}],
        )
except BudgetExceededError as e:
    print(f"✅ Budget killswitch works: {e}")
```

**Expected:** `BudgetExceededError` raised on second call (or first if tokens > micro-budget).

---

## 12. Provider Enrichment Consistency

These are already covered by the automated integration tests, but verify them before publishing when patcher logic changes.

```bash
pytest -q tests/test_integration_frameworks.py -k "openai_success_without_usage or anthropic_finalize_trace_without_usage or watsonx_finalize_trace_without_usage or drift_detection_with_baseline or anthropic_patcher_evaluate_trace_called or watsonx_patcher_evaluate_trace_called"
```

**Expected:**
- OpenAI successful responses still compute drift even when `usage` is absent
- Anthropic successful responses still compute drift even when `usage` is absent
- watsonx successful responses still compute drift even when token counts are absent
- Waste / drift / tags / cost enrichment remains consistent with the common trace model

---

## 13. Dashboard Smoke Test

```bash
# After running any test above:
llm-debug serve
# Open http://localhost:7777
```

**Dashboard checklist:**
- [ ] Traces table loads with rows
- [ ] **MODEL** column shows actual model name (not "unknown")  
- [ ] **TOKENS** column shows numbers (not `—`)  
- [ ] **LATENCY** column populated
- [ ] **CTX** column shows context usage for recognized models (for example `qwen2.5`, `gpt-4o`, `granite4`)
- [ ] **TAGS** column shows tags where set
- [ ] **DRIFT** column shows scores where `baseline=` was used
- [ ] **WASTE** column shows ⚠️ for repetitive prompts
- [ ] **PII** column shows ⚠️ for redacted traces
- [ ] **QUERY** column shows the user-facing question text
- [ ] Search box filters rows (try typing `rag`, `demo`, `error`)
- [ ] Quick-filter pill buttons (RAG / WASTE / DRIFT / ERROR) work
- [ ] Clicking a Trace ID opens detail view with full prompt + response
- [ ] Detail view shows **Context Utilization** in Quality Stats for recognized models
- [ ] Pagination works (if > 20 traces)
- [ ] Timestamp column shows correct time

---

## 14. Unit Test Suite

```bash
# Full suite
pytest tests/ -v

# Targeted
pytest tests/test_debugger.py -v          # core context manager
pytest tests/test_integration_frameworks.py -v  # provider + LangChain integrations
pytest tests/test_auto_instrument.py -v         # zero-code LangChain hook
pytest tests/test_rag.py -v               # RAG checks
```

**Expected:** All tests green. ≥ 16 tests pass.

---

## 15. Real-World End-to-End (LangChain + Ollama)

```bash
# Clear old traces first
llm-debug clear   # or: rm .llm_traces/traces.jsonl

# Run the real-world Ollama script
python test_realworld_ollama.py
```

**Expected output:**
```
══════════════════════════════════════════════════════════════════════
  RESULTS: 9/9 passed
  ✅ All tests passed!
══════════════════════════════════════════════════════════════════════
```

---

## 16. Pre-Publish Build Check

```bash
# Check the package builds cleanly
pip install build
python -m build

# Inspect the dist
ls dist/
# Should see: llm_debugger-0.1.0-py3-none-any.whl  and  llm_debugger-0.1.0.tar.gz

# Test install from wheel in a fresh venv
python -m venv /tmp/test_venv
source /tmp/test_venv/bin/activate
pip install dist/llm_debugger-0.1.0-py3-none-any.whl
python -c "from llm_debugger import llm_debug; print('✅ Import works')"
llm-debug --help
deactivate
```

**Expected:** Clean build, import works from wheel, CLI available.

---

## Quick Checklist Summary

| # | Feature | Local (Ollama) | Cloud (OpenAI) |
|---|---|---|---|
| 1 | Package imports cleanly | ✅ | ✅ |
| 2 | Context manager + decorator | — | test with OpenAI |
| 3 | LangChain callback handler | test with Ollama | — |
| 3a | LangChain auto_instrument | test with Ollama | — |
| 4 | Model name in traces | ✅ | ✅ |
| 5 | Token counts in traces | ✅ | ✅ |
| 6 | PII redaction | ✅ | ✅ |
| 7 | Token waste detection | ✅ | ✅ |
| 8 | Semantic drift | ✅ | ✅ |
| 9 | RAG checks + alias | ✅ | ✅ |
| 10 | Conversation tracking | ✅ | ✅ |
| 11 | checks=["all"] shorthand | ✅ | ✅ |
| 12 | OpenAI / Anthropic / watsonx enrichment consistency | — | ✅ |
| 12 | Budget killswitch | — | test with OpenAI |
| 13 | Dashboard — all columns | ✅ | ✅ |
| 14 | Unit tests pass | ✅ | ✅ |
| 15 | Wheel build + install | ✅ | ✅ |
