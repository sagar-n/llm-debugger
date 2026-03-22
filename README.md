# 🔍 LLM Debugger

A lightweight, zero-config Python toolkit to **trace, debug, and monitor** your LLM application calls — locally, with no external observability server required.

Works with **OpenAI**, **Anthropic**, **IBM Watsonx.ai**, and **LangChain/LangGraph** out of the box.

---

## ✨ Features at a Glance

| Feature | How to enable |
|---|---|
| Automatic tracing | `with llm_debug() as dbg:` |
| Wallet / budget killswitch | `max_budget=0.05` |
| PII & secrets redaction | `redact_pii=True` |
| Token waste detection | `warn_inefficient_prompts=True` |
| Semantic drift detection | `baseline="name"`, `drift_threshold=0.3` |
| RAG pipeline debugging | `trace_rag=True` |
| Conversation grouping | `conversation_id="session-123"` |
| Beautiful terminal UI | enabled by default |
| Local web dashboard | `llm-debug serve` |
| Trace replay | `llm-debug replay <trace_id>` |
| Zero-code LangChain integration | `auto_instrument()` |
| Manual LangChain integration | `LLMDebuggerCallbackHandler` |

---

## 📦 Installation

```bash
pip install -e .
# With test dependencies
pip install -e ".[test]"
# With LangChain support
pip install -e ".[langchain]"
```

---

## 🚀 Quick Start

### 1. Context Manager

```python
from openai import OpenAI
from llm_debugger import llm_debug

client = OpenAI(api_key="YOUR_API_KEY")

with llm_debug() as dbg:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Explain quantum entanglement briefly."}]
    )

# Auto-prints a color-coded terminal report when the block exits
report = dbg.report()
print("Latency:", report.trace.latency_ms, "ms")
print("Tokens:", report.trace.usage["total_tokens"])
```

### 2. Decorator

```python
from llm_debugger import debug_llm
from openai import OpenAI

client = OpenAI(api_key="YOUR_API_KEY")

@debug_llm(checks=["prompt_lint", "hallucination"], debug_name="summarizer")
def summarize(text: str):
    return client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": f"Summarize: {text}"}]
    )

summarize("It was a dark and stormy night...")
# CLI report auto-prints on return
```

---

## 💰 Wallet Protector (Budget Killswitch)

Stop runaway spend instantly. If the total cost in a session exceeds `max_budget`, the next call raises `BudgetExceededError` **before** hitting the API.

```python
from llm_debugger import llm_debug
from llm_debugger.patcher import BudgetExceededError

with llm_debug(max_budget=0.05, enable_cli=False) as dbg:
    try:
        client.chat.completions.create(model="gpt-4", messages=[...])
        client.chat.completions.create(model="gpt-4", messages=[...])  # raises if over budget
    except BudgetExceededError as e:
        print(f"Budget exceeded: {e}")
```

---

## 🔒 PII & Secrets Redaction

Prevent sensitive data from ever reaching the LLM API. Strips OpenAI keys, AWS credentials, SSNs, and more — in-place, before the network call.

```python
with llm_debug(redact_pii=True) as dbg:
    client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": "My key is sk-abc123... help me debug"}]
    )

report = dbg.report()
print(report.trace.pii_redacted)   # ["OPENAI_KEY"]
print(report.trace.messages[0]["content"])  # "My key is **REDACTED**... help me debug"
```

---

## 🗑️ Token Waste Detection

Catch bloated, highly repetitive, or lopsided prompts that cost money without adding value.

```python
with llm_debug(warn_inefficient_prompts=True) as dbg:
    client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": long_repetitive_prompt}]
    )

report = dbg.report()
if report.trace.inefficient_prompt:
    print("⚠️ Waste detected:", report.trace.token_waste_analysis)
    # e.g. "Massive context: 2000 prompt tokens but only 3 completion tokens"
```

**What it detects:**
- Prompts > 1000 tokens with < 5% unique vocabulary (highly repetitive)
- Massive prompt-to-completion token ratios (e.g., 2000 input → 3 output)

---

## 📉 Semantic Drift Detection

Track when your model's responses start drifting from a known-good baseline — useful for catching regressions after prompt changes or model upgrades.

```python
from llm_debugger import llm_debug, LLMDebugger

# Step 1: Save a baseline from your current "good" run
with llm_debug(enable_cli=False) as dbg:
    client.chat.completions.create(model="gpt-4o", messages=[...])

debugger = LLMDebugger()
debugger.save_baseline("prod_baseline")  # saves to .llm_traces/baselines/prod_baseline.json

# Step 2: In future runs, compare against baseline
with llm_debug(baseline="prod_baseline", drift_threshold=0.3) as dbg:
    client.chat.completions.create(model="gpt-4o", messages=[...])

report = dbg.report()
print(f"Drift score: {report.trace.drift_score:.2f}")
if report.trace.drift_alert:
    print("🚨 Significant semantic drift detected!")
```

---

## 💬 Conversation Tracking

Group multi-turn traces under a single conversation ID — visible in the dashboard with a coloured badge.

```python
conv_id = "session-user-42"

for user_message in conversation_turns:
    with llm_debug(conversation_id=conv_id, enable_cli=False):
        client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": user_message}]
        )
```

All traces with the same `conversation_id` appear grouped in the dashboard view.

---

## 🗂️ RAG Pipeline Debugging

Get deep visibility into retrieval quality, context relevance, and hallucination risk in RAG workflows.

```python
with llm_debug(
    checks=["rag_retrieval", "rag_hallucination", "rag_relevance", "rag_bloat", "rag_diversity"],
    trace_rag=True
) as dbg:
    # Log your retrieval step
    dbg.record_rag_retrieval(
        query="What is quantum entanglement?",
        retrieved=[
            {"id": "chunk-1", "score": 0.92, "text": "Quantum entanglement is a phenomenon..."},
            {"id": "chunk-2", "score": 0.63, "text": "Entanglement correlations persist..."},
        ],
        ground_truth_ids=["chunk-1"],   # optional: for precision/recall scoring
    )

    # Your actual LLM call
    client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Explain quantum entanglement."}]
    )

report = dbg.report()
print(report.trace.rag["query"])          # "What is quantum entanglement?"
print(len(report.trace.rag["retrieved"])) # 2
```

**RAG checks available:**

| Check | What it flags |
|---|---|
| `rag_retrieval` | Low precision/recall vs ground truth IDs |
| `rag_hallucination` | Response claims not supported by retrieved context |
| `rag_relevance` | Retrieved chunks don't match the query keywords |
| `rag_bloat` | Too many chunks fetched but most are unused by the model |
| `rag_diversity` | Retrieved chunks are near-duplicate (redundant splitting) |

---

## 🔗 LangChain & LangGraph Integration

For zero-code instrumentation, enable the global LangChain hook once and keep the rest of your app unchanged.

```python
import llm_debugger as dbg

dbg.auto_instrument(
    enable_cli=True,
    checks=["all"],
    debug_name="auto-debug",
    tags=["rag", "ollama"],
)

# Existing LangChain code stays unchanged
result = rag_chain.invoke({"question": "What is quantum computing?"})
```

Use `dbg.disable_auto_instrument()` to remove the hook.
When a LangChain retriever runs before the next model call, retrieved documents are attached automatically as RAG context.
Tags for LangChain traces should be passed to `auto_instrument(...)` when you use the zero-code path.

If you want per-chain control instead, pass `LLMDebuggerCallbackHandler` explicitly.

Pass `LLMDebuggerCallbackHandler` to any LangChain chain or graph — no code changes required to your chain logic.

```python
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from llm_debugger.langchain import LLMDebuggerCallbackHandler

debugger_cb = LLMDebuggerCallbackHandler(
    checks=["prompt_lint", "hallucination"],
    warn_inefficient_prompts=True,
    baseline="prod_baseline",       # optional: drift detection
    drift_threshold=0.3,
    debug_name="my_chain"
)

llm = ChatOpenAI(model="gpt-4o", openai_api_key="YOUR_KEY")
chain = PromptTemplate.from_template("Tell me about {topic}") | llm

chain.invoke(
    {"topic": "quantum computing"},
    config={"callbacks": [debugger_cb]}
)

# Access all captured traces
for trace in debugger_cb.traces:
    print(trace.model_name, trace.latency_ms, trace.drift_score)
```

---

## 🌐 Multi-Provider Support

The debugger auto-detects and patches whichever SDK is installed. No extra configuration needed.

```python
# Anthropic — works identically
import anthropic
client = anthropic.Anthropic(api_key="YOUR_ANTHROPIC_KEY")

with llm_debug(warn_inefficient_prompts=True) as dbg:
    client.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=1024,
        messages=[{"role": "user", "content": "Hello, Claude!"}]
    )
```

```python
# IBM Watsonx.ai — works identically
from ibm_watsonx_ai.foundation_models import ModelInference

model = ModelInference(model_id="ibm/granite-3-8b-instruct", ...)

with llm_debug() as dbg:
    response = model.generate_text("Explain transformers in simple terms.")
```

---

## 🖥️ Local Web Dashboard

```bash
llm-debug serve           # default port 7777
llm-debug serve --port 8080
```

The dashboard shows all your traces in a searchable, paginated table with:
- **Waste 🗑️** column — hover to see the waste analysis message
- **Drift** column — score + ⚠️ alert badge when threshold is crossed
- **Ctx** column — prompt context-window utilization for recognized models
- **Query** preview — truncated prompt visible inline
- **Conversation badge** — 💬 groups multi-turn sessions
- **Tags** column — tags from `llm_debug(...)`, manual callbacks, or `auto_instrument(...)`

Navigate to `/view?id=<trace_id>` for a full per-trace quality breakdown including checks, suggestions, and diffs.

```bash
# Compare two traces side-by-side
open http://localhost:7777/diff?a=<traceA_id>&b=<traceB_id>
```

---

## ⏪ Replay Any Past Call

```bash
llm-debug replay <trace_uuid>
# Override model to compare performance
llm-debug replay <trace_uuid> --model gpt-4o-mini
```

---

## ✅ Available Checks

| Check | Description |
|---|---|
| `prompt_lint` | Missing task/role/constraints/format, ambiguous phrasing |
| `failure_detection` | Empty/trivial response, refusal language, near-truncation |
| `hallucination` | Heuristic hallucination risk scoring |
| `schema` | JSON parsing + required key validation |
| `context_window` | Warns when prompt tokens exceed 85% of model's limit |
| `rag_retrieval` | Retrieval precision/recall against ground truth |
| `rag_hallucination` | Grounding check: response vs retrieved context overlap |
| `rag_relevance` | Query–chunk keyword alignment |
| `rag_bloat` | Unused retrieved chunks (high top-k, low utilization) |
| `rag_diversity` | Pairwise chunk redundancy / duplicate splitting |

---

## 🧪 Running Tests

```bash
pytest tests/test_debugger.py tests/test_integration_frameworks.py -v
```

All tests use mocked LLM APIs — no API keys or network required.

---

## 📁 Trace File Format

Traces are appended to `.llm_traces/traces.jsonl` automatically:

```json
{
  "trace_id": "d147b654-1711-4993-b2fd-50a4e5f2a7ba",
  "model_name": "gpt-4o",
  "latency_ms": 342.5,
  "usage": {"prompt_tokens": 70, "completion_tokens": 110, "total_tokens": 180},
  "cost": 0.00102,
  "pii_redacted": [],
  "inefficient_prompt": false,
  "token_waste_analysis": null,
  "drift_score": 0.12,
  "drift_alert": false,
  "conversation_id": "session-user-42",
  "rag": {},
  "error": null,
  "tags": []
}
```
