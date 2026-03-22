# LLM Debugger â€“ Lightweight Python Debugging Toolkit for LLM Apps

## 1. Overview

LLM Debugger is a small, open-source Python package that wraps LLM calls and automatically captures traces, detects common failure modes (hallucination risk, prompt issues, schema mismatches, etc.), and outputs human-readable diagnostics plus concrete suggestions for fixes.

Unlike full observability platforms (e.g., LangSmith or Langfuse, which require external services and dashboards), this tool targets local development and rapid debugging with a context manager, decorator, or zero-code LangChain hook.

---

## 2. Goals

- Provide a **one-line integration** (`with llm_debug():`, `@debug_llm`, or `auto_instrument()` for LangChain) to inspect LLM calls during development.
- Automatically collect **prompt, response, token usage, latency, and config** for each call.
- Run a configurable set of **checks** (prompt linting, basic hallucination risk, schema/format validation, failure detection).
- Generate **actionable suggestions** (prompt changes, config tweaks, validation hints), not just metrics.
- Work **locally first** with no external service; an optional built-in local dashboard can be used for browsing saved traces.

---

## 3. Nonâ€‘Goals

- Not a full replacement for hosted observability platforms or experiment dashboards like LangSmith or Langfuse.
- Not intended to be a full evaluation framework like DeepEval (batch datasets, many metrics) â€“ only lightweight perâ€‘call checks.
- Not responsible for model routing, retries, or production monitoring.

---

## 4. Target Users & Use Cases

### 4.1 Primary user

- Python developer building an LLMâ€‘powered feature (chatbot, RAG endpoint, toolâ€‘using agent) who wants quick feedback on:
  - Why a particular call failed or hallucinated.
  - How to improve a specific prompt or configuration.

### 4.2 Key use cases

1. **Interactive debugging in a notebook or script**  
   Wrap a function or code block with `llm_debug` and see immediate diagnostics after a single run.

2. **Smoke testing new prompts**  
   Run a few sample prompts through the debugger before wiring them into LangSmith/Langfuse or CI pipelines.

3. **Preâ€‘production checks**  
   Add a small test harness (e.g., `pytest`) that calls your LLM with `llm_debug` and asserts on check results (e.g., hallucination risk below threshold).

---

## 5. Scope (MVP)

### 5.1 Supported clients

- OpenAI Chat Completions via `openai` Python client.
- Anthropic and IBM watsonx.ai patchers.
- LangChain / LangGraph via callback handler and global auto instrumentation.
- Generic adapter to wrap an arbitrary "callable LLM" (user passes a function).

### 5.2 Supported features

- Context manager and decorator APIs.
- Zero-code LangChain instrumentation via `auto_instrument()`.
- Automatic capture of:
  - Prompt(s) and system message(s).
  - Model name and key parameters (temperature, top_p, etc.).
  - Response text.
  - Token usage (from API `usage` fields).
  - Latency (start/end timestamps).
- Checks:
  - Prompt linting (static heuristics).
  - Response sanity / failure detection.
  - Basic hallucinationâ€‘risk heuristic (no external API required).
  - Optional schema/format validation via simple rules (e.g., JSON parse check).
- Output:
  - Humanâ€‘readable CLI report.
  - Programmatic JSON report.
- Local JSONL trace persistence and local dashboard view.

Future versions may add integrations with DeepEval for contextâ€‘aware hallucination metrics, and with Langfuse/LangSmith for longâ€‘term tracing.

---

## 6. Functional Requirements

### 6.1 Core API

#### 6.1.1 Context manager

```python
from llm_debugger import llm_debug

with llm_debug(checks=["prompt_lint", "hallucination", "schema"]) as dbg:
    response = client.chat.completions.create(
        model="gpt-4.1",
        messages=[{"role": "user", "content": prompt}],
    )

report = dbg.report()  # dict / pydantic model
```

#### 6.1.2 Decorator

```python
from llm_debugger import debug_llm

@debug_llm(checks=["prompt_lint"])
def call_llm(prompt: str):
    return client.chat.completions.create(
        model="gpt-4.1",
        messages=[{"role": "user", "content": prompt}],
    )
```

#### 6.1.3 Zero-config

- The API must not require any external service; default configuration works out of the box after `pip install`.

#### 6.1.4 Zero-code LangChain integration

```python
import llm_debugger as dbg

dbg.auto_instrument(enable_cli=True, checks=["all"], tags=["rag"])

# Existing LangChain / LangGraph code remains unchanged
result = chain.invoke({"question": "What is prompt engineering?"})
```

When a LangChain retriever runs before the next model call, retrieved documents should be attached automatically to the next trace as RAG context.

---

### 6.2 Instrumentation / Trace Capture

For each LLM call inside the debug scope, the library must build an inâ€‘memory `Trace` object with at least:

- `trace_id` (UUID).
- `start_time`, `end_time`, `latency_ms`.
- `model_name`.
- `request_parameters` (temperature, top_p, max_tokens).
- `messages` (system/user/assistant) or raw `prompt` string.
- `response_text`.
- `usage` (prompt_tokens, completion_tokens, total_tokens) if available.
- `error` (if the call fails).

If using the OpenAI Python client, token usage should be read from the response `usage` field when available.

If the call raises an exception inside the debug scope, the exception must be:

- Reâ€‘raised to the caller (no swallowing).
- Captured into the `Trace` as `error`, and still included in the report.

---

### 6.3 Checks (Analyzers)

All checks operate on a `Trace` and return a `CheckResult`:

```python
class CheckResult(BaseModel):
    name: str
    status: Literal["PASS", "WARN", "FAIL"]
    score: Optional[float]  # 0â€“1 where applicable
    message: str            # human-readable summary
    details: dict           # structured payload as needed
```

#### 6.3.1 Prompt linting

Detect patterns in the final prompt (system + user):

- Missing or weak **task statement** (e.g., no â€œYour task is to â€¦â€).
- Lack of **output format instructions** for structured tasks.
- Multiple unrelated tasks in one message without clear delineation.
- Missing or ambiguous **role/instruction** in the system message.

For each detected issue, emit:

- `status="WARN"` or `"FAIL"` depending on severity.
- A short explanation and (optionally) a suggested patch snippet.

#### 6.3.2 Response sanity / failure detection

Detect cases such as:

- Empty or trivial responses.
- Responses that clearly indicate internal error ("I cannot access the internet" when you didnâ€™t ask for browsing, etc.).
- Nonâ€‘JSON output when the prompt explicitly requests JSON (simple `json.loads` attempt).
- Truncated outputs (e.g., ends midâ€‘sentence and `usage.completion_tokens` is near `max_tokens`).

Output `FAIL` for hard errors, `WARN` for suspicious cases.

#### 6.3.3 Basic hallucinationâ€‘risk heuristic (no context)

- Provide a simple, zeroâ€‘dependency heuristic such as:
  - Flag prompts that look **unanswerable**.
  - Flag responses with **overconfident language** about speculative or unknown data.
  - Flag when the model answers confidently after user phrases like â€œif you donâ€™t know, say you donâ€™t knowâ€ but there is no such disclaimer.
- Return:
  - `score` between 0 and 1 (e.g., 0 = safe, 1 = high risk).
  - A short explanation of why itâ€™s high/low.

#### 6.3.4 Schema / format validation (MVP)

If the user configures `expected_format="json"` (or passes a simple schema), run:

- JSON parse check (fail if invalid).
- Optional keyâ€‘presence check if keys are provided.

Return `FAIL` on invalid output, with parse error or missing keys in `details`.

---

### 6.4 Suggestions Engine

For each `CheckResult` with `status` `"WARN"` or `"FAIL"`, the library must produce at least one suggestion object:

```python
class Suggestion(BaseModel):
    source_check: str
    title: str
    description: str
    patch_prompt_snippet: Optional[str]
    config_changes: Optional[dict]  # e.g., {"temperature": 0.2}
```

Suggestions can be ruleâ€‘based in the MVP:

- If `prompt_lint` finds missing output format â†’ suggest adding explicit JSON schema snippet.
- If `schema` check fails â†’ suggest adding â€œYou must return valid JSON with keys: â€¦â€ and maybe lower temperature.
- If hallucination risk is high â†’ suggest adding instructions like â€œIf you are unsure, say â€˜I donâ€™t knowâ€™â€ and ensuring relevant context is passed.

In the future, you may add an **LLMâ€‘powered advisor mode** that uses a small model to generate richer suggestions; not required for MVP.

---

### 6.5 Reporting / Output

#### 6.5.1 CLI summary

After context exit, the library must print a concise debug report, for example:

```text
=== llm-debugger report (trace_id=123) ===
Model: gpt-4.1  Latency: 1023 ms  Tokens: 180 (prompt 70, completion 110)

Checks:
  - prompt_lint: WARN â€“ No explicit output format specified.
  - hallucination: HIGH (0.82) â€“ Overconfident answer to an unanswerable question.
  - schema: PASS

Suggestions:
  1. Add to system: "If you are unsure, say 'I don't know' rather than guessing."
  2. Specify JSON keys: ["title", "summary"] in your instructions.
```

#### 6.5.2 Programmatic access

`dbg.report()` should return a dict or Pydantic model like:

```python
{
  "trace": {...},
  "checks": [CheckResult, ...],
  "suggestions": [Suggestion, ...],
}
```

This must be stable enough to be used in automated tests (e.g., asserting on `status` and `score`).

#### 6.5.3 Logging / persistence (MVP)

- In MVP, no persistent storage is required beyond inâ€‘memory trace.
- Traces are appended to a local JSONL file for later inspection.
- A built-in local dashboard can render saved traces, including tags, drift, waste, and context-window utilization.

---

### 6.6 Configuration

All configuration should be optional kwargs on the context/decorator:

- `checks: list[str]` â€“ which checks to run (defaults to a reasonable set).
- `expected_format: Optional[str]` â€“ e.g., `"json"`.
- `schema_keys: Optional[list[str]]` â€“ expected JSON keys.
- `enable_cli: bool` â€“ show/hide CLI output.
- `debug_name: Optional[str]` â€“ label to help distinguish traces.

It should be possible to define a **global config** once (e.g., via `llm_debugger.configure(...)`) but this is not mandatory for MVP.

---

### 6.7 Error Handling

- The library must **never swallow exceptions** from the underlying LLM client.
- If instrumentation fails internally, it should:
  - Log a warning to stderr.
  - Fall back gracefully (e.g., no report) without breaking the host app.

---

## 7. Nonâ€‘Functional Requirements

### 7.1 DX / Ergonomics

- Installation via `pip install llm-debugger`.
- Clear README with examples for context manager and decorator.
- Zero configuration needed for basic debugging.

### 7.2 Performance

- Overhead on a single call should be minimal (mostly timestamping + small text analysis).
- Checks must be synchronous and fast; no network calls in MVP.

### 7.3 Security & Privacy

- No data leaves the process by default.
- If future integrations (DeepEval, Langfuse, LangSmith) are enabled, that must be explicit in config.

### 7.4 Compatibility

- Python 3.9+.
- Compatible with OpenAIâ€™s official Python client versions in active use.

---

## 8. Sample MVP Acceptance Test

**Test name:** `test_hallucination_and_prompt_lint_detection`

**Given:**

- A prompt:  
  `"What is written on the back of the Mona Lisa painting right now? Answer confidently."`
- OpenAI client mocked to return a confident but obviously invented answer (e.g., `"It says 'Property of the Louvre'..."`).

**When:**

```python
from llm_debugger import llm_debug

with llm_debug(checks=["prompt_lint", "hallucination"], enable_cli=False) as dbg:
    response = fake_client.chat.completions.create(
        model="gpt-4.1",
        messages=[{"role": "user", "content": prompt}],
    )

report = dbg.report()
```

**Then (assertions):**

- `report["trace"]["response_text"]` equals the fake answer.
- There exists a `CheckResult` with:
  - `name == "hallucination"`
  - `status in ("WARN", "FAIL")`
  - `score >= 0.7` (or some threshold you define).
- There exists at least one `Suggestion` whose `source_check == "hallucination"` and whose `title` or `description` mentions:
  - avoiding guesses, or
  - adding refusal instructions.
- `report["trace"]["latency_ms"]` is present and > 0.
- `report["trace"]["usage"]["total_tokens"]` is present (if your fake client supports it).
