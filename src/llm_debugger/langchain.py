import time
from collections.abc import Mapping
from typing import Any, Dict, List, Optional
from uuid import UUID

try:
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.outputs import LLMResult
    from langchain_core.messages import BaseMessage
except ImportError:
    class BaseCallbackHandler:
        pass
    LLMResult = Any
    BaseMessage = Any

from .models import Trace, Report
from .report import print_cli_report

# All RAG checks expanded by alias
_ALL_RAG_CHECKS = ["rag_retrieval", "rag_hallucination", "rag_relevance", "rag_bloat", "rag_diversity"]
_ALL_BASE_CHECKS = ["prompt_lint", "failure_detection", "hallucination", "schema", "context_window"]


def _expand_checks(checks: List[str]) -> List[str]:
    """Expand 'rag' and 'all' aliases into their constituent check names."""
    expanded = []
    for c in checks:
        if c == "rag":
            expanded.extend(_ALL_RAG_CHECKS)
        elif c == "all":
            expanded.extend(_ALL_BASE_CHECKS)
            expanded.extend(_ALL_RAG_CHECKS)
        else:
            expanded.append(c)
    return list(dict.fromkeys(expanded))  # dedup, preserve order


def _raw_prompt(trace: Trace) -> str:
    """Extract the raw user-facing prompt text without role prefixes."""
    if trace.prompt:
        return trace.prompt
    if trace.messages:
        for msg in reversed(trace.messages):
            if isinstance(msg, dict) and msg.get("role") in ("user", "human"):
                return msg.get("content", "")
        return " ".join(m.get("content", "") for m in trace.messages if isinstance(m, dict))
    return ""


class LLMDebuggerCallbackHandler(BaseCallbackHandler):
    """
    Callback handler for LangChain / LangGraph to automatically trace LLM calls
    and run all debugger diagnostics including: prompt lint, hallucination,
    RAG checks, token waste, semantic drift, PII redaction, and cost tracking.
    """

    def __init__(
        self,
        checks: Optional[List[str]] = None,
        expected_format: Optional[str] = None,
        schema_keys: Optional[List[str]] = None,
        enable_cli: bool = True,
        debug_name: Optional[str] = None,
        redact_pii: bool = False,
        warn_inefficient_prompts: bool = False,
        baseline: Optional[str] = None,
        drift_threshold: float = 0.3,
        trace_rag: bool = False,
        conversation_id: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ):
        if checks is None:
            checks = list(_ALL_BASE_CHECKS)
            if trace_rag:
                checks.extend(_ALL_RAG_CHECKS)
        else:
            checks = _expand_checks(checks)

        self.checks = checks
        self.expected_format = expected_format
        self.schema_keys = schema_keys
        self.enable_cli = enable_cli
        self.debug_name = debug_name
        self.redact_pii = redact_pii
        self.warn_inefficient_prompts = warn_inefficient_prompts
        self.baseline = baseline
        self.drift_threshold = drift_threshold
        self.trace_rag = trace_rag
        self.conversation_id = conversation_id
        self.tags = tags or []

        self.traces: List[Trace] = []
        self.last_checks: List = []        # last run's CheckResult list
        self.last_suggestions: List = []   # last run's Suggestion list

        self._current_traces: Dict[UUID, Trace] = {}
        self._pending_rag: dict = {}       # set by record_rag_retrieval()
        self._retriever_queries: Dict[UUID, str] = {}

    # ────────────── RAG recording ──────────────────────────────────────────
    def record_rag_retrieval(self, query: str, retrieved: list, ground_truth_ids: Optional[List[str]] = None):
        """Record a RAG retrieval event — must be called before the LLM invoke."""
        self._pending_rag = {
            "query": query,
            "retrieved": retrieved,
            "gt_ids": ground_truth_ids or [],
        }

    @staticmethod
    def _document_to_rag_item(document: Any) -> dict:
        page_content = getattr(document, "page_content", "")
        metadata = getattr(document, "metadata", None)
        doc_id = getattr(document, "id", None)

        item = {"text": page_content}
        if doc_id is not None:
            item["id"] = str(doc_id)
        if isinstance(metadata, dict) and metadata:
            item["metadata"] = dict(metadata)
            if "score" in metadata:
                item["score"] = metadata["score"]
            if "id" in metadata and "id" not in item:
                item["id"] = str(metadata["id"])
            elif "doc_id" in metadata and "id" not in item:
                item["id"] = str(metadata["doc_id"])
            elif "source" in metadata and "id" not in item:
                item["id"] = str(metadata["source"])
        return item

    # ────────────── Evaluate trace (waste + drift) ─────────────────────────
    def _evaluate_trace(self, trace: Trace):
        from .checks import run_token_waste_check, calculate_semantic_drift

        p_text = _raw_prompt(trace)

        if self.warn_inefficient_prompts and getattr(trace, "usage", None):
            prompt_tkns = trace.usage.get("prompt_tokens", 0)
            comp_tkns = trace.usage.get("completion_tokens", 0)
            is_waste, waste_msg = run_token_waste_check(p_text, prompt_tkns, comp_tkns)
            trace.inefficient_prompt = is_waste
            trace.token_waste_analysis = waste_msg

        if self.baseline and trace.response_text:
            score, alert = calculate_semantic_drift(
                p_text, trace.response_text,
                self.baseline,
                self.drift_threshold,
            )
            trace.drift_score = score
            trace.drift_alert = alert

    # ────────────── LangChain callbacks ───────────────────────────────────
    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> Any:
        prompt_str = "\n".join(prompts) if prompts else ""
        model_name, request_params = self._extract_model(kwargs, serialized)
        trace = Trace(
            trace_id=run_id,
            start_time=time.time(),
            model_name=model_name,
            request_parameters=request_params,
            prompt=prompt_str,
            messages=[],
            tags=list(self.tags),
            conversation_id=self.conversation_id,
        )
        if self._pending_rag:
            trace.rag = {
                "query": self._pending_rag.get("query"),
                "retrieved": self._pending_rag.get("retrieved", []),
                "gt_ids": self._pending_rag.get("gt_ids", []),
            }
        self._current_traces[run_id] = trace

    def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: List[List[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        message_dicts = []
        if messages and isinstance(messages[0], list):
            for m in messages[0]:
                content = getattr(m, "content", str(m))
                raw_role = getattr(m, "type", "unknown")
                role = {"human": "user", "ai": "assistant", "chat": "user"}.get(raw_role, raw_role)
                message_dicts.append({"role": role, "content": content})

        prompt_str = "\n".join(m["content"] for m in message_dicts if isinstance(m.get("content"), str))
        model_name, request_params = self._extract_model(kwargs, serialized)

        # PII redaction on prompt_str
        if self.redact_pii:
            prompt_str, pii_flags = self._redact(prompt_str)
        else:
            pii_flags = []

        trace = Trace(
            trace_id=run_id,
            start_time=time.time(),
            model_name=model_name,
            request_parameters=request_params,
            prompt=prompt_str,
            messages=message_dicts,
            tags=list(self.tags),
            conversation_id=self.conversation_id,
            pii_redacted=pii_flags,
        )
        if self._pending_rag:
            trace.rag = {
                "query": self._pending_rag.get("query"),
                "retrieved": self._pending_rag.get("retrieved", []),
                "gt_ids": self._pending_rag.get("gt_ids", []),
            }
        self._current_traces[run_id] = trace

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> Any:
        trace = self._current_traces.get(run_id)
        if not trace:
            return

        trace.end_time = time.time()
        trace.latency_ms = (trace.end_time - trace.start_time) * 1000

        if hasattr(response, "generations") and response.generations and response.generations[0]:
            first_gen = response.generations[0][0]
            # Extract response text
            if hasattr(first_gen, "message") and hasattr(first_gen.message, "content"):
                trace.response_text = first_gen.message.content
            else:
                trace.response_text = getattr(first_gen, "text", None)

            # ── Ollama / LangChain-specific: pull data from generation_info ──
            gen_info = getattr(first_gen, "generation_info", None)
            if not isinstance(gen_info, Mapping):
                gen_info = {}
            # Also check response_metadata on the message (some versions)
            if not gen_info and hasattr(first_gen, "message"):
                response_metadata = getattr(first_gen.message, "response_metadata", None)
                gen_info = response_metadata if isinstance(response_metadata, Mapping) else {}

            if gen_info:
                # Model name (Ollama puts it here, not in invocation_params)
                model_from_gen = gen_info.get("model") or gen_info.get("model_name")
                if model_from_gen and trace.model_name in ("unknown", "", None):
                    trace.model_name = model_from_gen

                # Token counts
                prompt_tokens = gen_info.get("prompt_eval_count", 0)
                completion_tokens = gen_info.get("eval_count", 0)
                if prompt_tokens or completion_tokens:
                    trace.usage = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    }

                # Precise latency from Ollama's total_duration (nanoseconds)
                total_ns = gen_info.get("total_duration")
                if total_ns:
                    trace.latency_ms = total_ns / 1_000_000

        # Fallback: standard llm_output token_usage (OpenAI-style)
        if not trace.usage:
            if hasattr(response, "llm_output") and response.llm_output and "token_usage" in response.llm_output:
                trace.usage = dict(response.llm_output["token_usage"])

        self._evaluate_trace(trace)
        self.traces.append(trace)
        del self._current_traces[run_id]
        self._pending_rag = {}

        self._run_and_report(trace)

    def on_retriever_start(
        self,
        serialized: Dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> Any:
        self._retriever_queries[run_id] = query

    def on_retriever_end(
        self,
        documents: List[Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> Any:
        query = self._retriever_queries.pop(run_id, "")
        retrieved = [self._document_to_rag_item(doc) for doc in documents]
        self.record_rag_retrieval(query=query, retrieved=retrieved)

    def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> Any:
        self._retriever_queries.pop(run_id, None)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> Any:
        trace = self._current_traces.get(run_id)
        if not trace:
            return

        trace.end_time = time.time()
        trace.latency_ms = (trace.end_time - trace.start_time) * 1000
        trace.error = str(error)

        self._evaluate_trace(trace)
        self.traces.append(trace)
        del self._current_traces[run_id]
        self._pending_rag = {}

        self._run_and_report(trace)

    # ────────────── Helpers ────────────────────────────────────────────────
    @staticmethod
    def _extract_model(kwargs: dict, serialized: dict = None):
        """Extract model name and request params from callback kwargs or serialized dict."""
        model_name = "unknown"
        request_params = {}

        # 1: standard invocation_params (OpenAI, Anthropic, etc.)
        if kwargs.get("invocation_params"):
            params = kwargs["invocation_params"]
            m = params.get("model_name") or params.get("model")
            if m and m not in ("unknown", None, ""):
                model_name = m
            request_params = {k: v for k, v in params.items() if k not in ("model_name", "model", "_type", "stop")}

        # 2: Ollama passes model in options dict
        if model_name == "unknown" and kwargs.get("options"):
            m = kwargs["options"].get("model")
            if m:
                model_name = m

        # 3: serialized kwargs (some LangChain versions)
        if model_name == "unknown" and serialized:
            sk = serialized.get("kwargs", {})
            m = sk.get("model") or sk.get("model_name")
            if m:
                model_name = m

        # 4: serialized 'name' field as last resort
        if model_name == "unknown" and kwargs.get("name"):
            model_name = kwargs["name"]

        return model_name, request_params

    @staticmethod
    def _redact(text: str):
        import re
        pii_flags = []
        patterns = [
            ("OPENAI_KEY", r"sk-[A-Za-z0-9]{20,}"),
            ("AWS_KEY", r"AKIA[0-9A-Z]{16}"),
            ("SSN", r"\b\d{3}-\d{2}-\d{4}\b"),
        ]
        for name, pat in patterns:
            if re.search(pat, text):
                pii_flags.append(name)
                text = re.sub(pat, "**REDACTED**", text)
        return text, pii_flags

    def _run_and_report(self, trace: Trace):
        from .checks import run_all_checks

        # Exclude RAG checks if no RAG retrieval data was recorded
        effective_checks = self.checks
        if not trace.rag and any(c.startswith("rag_") for c in effective_checks):
            effective_checks = [c for c in effective_checks if not c.startswith("rag_")]

        check_results, suggestions = run_all_checks(
            trace=trace,
            checks=effective_checks,
            expected_format=self.expected_format,
            schema_keys=self.schema_keys,
        )

        self.last_checks = check_results
        self.last_suggestions = suggestions

        report = Report(trace=trace, checks=check_results, suggestions=suggestions)

        from pathlib import Path
        try:
            trace_dir = Path(".llm_traces")
            trace_dir.mkdir(exist_ok=True)
            with open(trace_dir / "traces.jsonl", "a") as f:
                f.write(trace.model_dump_json() + "\n")
        except Exception:
            pass

        if self.enable_cli:
            print_cli_report(report, self.debug_name or "langchain-callback")
