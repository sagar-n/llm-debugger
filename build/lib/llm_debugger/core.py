import statistics
import functools
from functools import wraps
from typing import Optional, List, Type, Callable
from .models import Trace, Report
from .checks import run_all_checks
from .report import print_cli_report
from .patcher import OpenAIPatcher
from .anthropic_patcher import AnthropicPatcher
from .watsonx_patcher import WatsonxPatcher


class LLMDebugger:
    """Core debugger instance — manages the context manager lifecycle and coordinates checks/reporting."""

    def __init__(
        self,
        checks: Optional[List[str]] = None,
        expected_format: Optional[str] = None,
        schema_keys: Optional[List[str]] = None,
        enable_cli: bool = True,
        debug_name: Optional[str] = None,
        redact_pii: bool = False,
        max_budget: Optional[float] = None,
        tags: Optional[List[str]] = None,
        response_model: Optional[Type] = None,
        on_budget_exceeded: Optional[Callable[[float], None]] = None,
        trace_rag: bool = False,
        conversation_id: Optional[str] = None,
        enable_cost_attribution: bool = False,
        warn_inefficient_prompts: bool = False,
        baseline: Optional[str] = None,
        drift_threshold: float = 0.3,
    ):
        _ALL_RAG_CHECKS = ["rag_retrieval", "rag_hallucination", "rag_relevance", "rag_bloat", "rag_diversity"]
        _ALL_BASE_CHECKS = ["prompt_lint", "failure_detection", "hallucination", "schema", "context_window"]

        if checks is None:
            checks = list(_ALL_BASE_CHECKS)
            if trace_rag:
                checks.extend(_ALL_RAG_CHECKS)
        else:
            # Expand aliases: 'rag' → all RAG checks, 'all' → everything
            expanded = []
            for c in checks:
                if c == "rag":
                    expanded.extend(_ALL_RAG_CHECKS)
                elif c == "all":
                    expanded.extend(_ALL_BASE_CHECKS)
                    expanded.extend(_ALL_RAG_CHECKS)
                else:
                    expanded.append(c)
            checks = list(dict.fromkeys(expanded))  # deduplicate, preserve order

        self.checks = checks
        self.expected_format = expected_format
        self.schema_keys = schema_keys
        self.enable_cli = enable_cli
        self.debug_name = debug_name
        self.redact_pii = redact_pii
        self.max_budget = max_budget
        self.tags = tags or []
        self.response_model = response_model
        self.on_budget_exceeded = on_budget_exceeded
        self.trace_rag = trace_rag
        self.conversation_id = conversation_id
        
        # New cost & drift features
        self.enable_cost_attribution = enable_cost_attribution
        self.warn_inefficient_prompts = warn_inefficient_prompts
        self.baseline = baseline
        self.drift_threshold = drift_threshold

        self._pending_rag: dict = {}

        self.total_cost: float = 0.0
        self.traces: List[Trace] = []

        _patcher_kwargs = dict(
            trace_collection=self.traces,
            redact_pii=redact_pii,
            max_budget=max_budget,
            debugger_instance=self,
            tags=self.tags,
            on_budget_exceeded=on_budget_exceeded,
        )
        self._patcher = OpenAIPatcher(**_patcher_kwargs)
        self._anthropic_patcher = AnthropicPatcher(**_patcher_kwargs)
        self._watsonx_patcher = WatsonxPatcher(**_patcher_kwargs)

    def _evaluate_trace(self, trace: Trace):
        from .checks import run_token_waste_check, calculate_semantic_drift
        
        # Extract plaintext prompt for heuristics (avoid render_prompt role prefixes)
        def _raw_prompt(t: Trace) -> str:
            if t.prompt:
                return t.prompt
            if t.messages:
                # Prefer last human/user turn for comparison
                for msg in reversed(t.messages):
                    if isinstance(msg, dict) and msg.get("role") in ("user", "human"):
                        return msg.get("content", "")
                # Fall back to concatenation of all messages
                return " ".join(m.get("content", "") for m in t.messages if isinstance(m, dict))
            return ""
        
        if self.warn_inefficient_prompts and getattr(trace, "usage", None):
            prompt_tkns = trace.usage.get("prompt_tokens", 0)
            comp_tkns = trace.usage.get("completion_tokens", 0)
            p_text = _raw_prompt(trace)
            is_waste, waste_msg = run_token_waste_check(p_text, prompt_tkns, comp_tkns)
            trace.inefficient_prompt = is_waste
            trace.token_waste_analysis = waste_msg
            
        if self.baseline and trace.response_text:
            p_text = _raw_prompt(trace)
            score, alert = calculate_semantic_drift(
                p_text, trace.response_text, 
                self.baseline,
                self.drift_threshold
            )
            trace.drift_score = score
            trace.drift_alert = alert

    def get_traces(self) -> List[Trace]:
        return self.traces
        
    def save_baseline(self, name: str):
        """Saves current captured traces locally as a baseline golden dataset."""
        import json, os
        from pathlib import Path
        
        if not self.traces:
            return
            
        base_dir = Path(".llm_traces/baselines")
        base_dir.mkdir(parents=True, exist_ok=True)
        
        target_file = base_dir / f"{name}.json"
        
        # Simple list of dict format
        dataset = []
        for t in self.traces:
            p = t.prompt or t.render_prompt()
            r = t.response_text or ""
            if p and r:
                dataset.append({"prompt": p, "response": r})
                
        if dataset:
            with open(target_file, "w") as f:
                json.dump(dataset, f, indent=2)
            print(f"✅ Saved baseline '{name}' with {len(dataset)} examples to {target_file}")

    def _consume_pending_rag(self) -> dict:
        if not self.trace_rag:
            self._pending_rag = {}
            return {}
        data = self._pending_rag or {}
        self._pending_rag = {}
        return data

    def record_rag(self, payload: dict):
        if not self.trace_rag:
            return
        if not isinstance(payload, dict):
            return
        for k, v in payload.items():
            self._pending_rag[k] = v

    def record_rag_retrieval(
        self,
        query: str,
        retrieved: list,
        *,
        ground_truth_ids: Optional[List[str]] = None,
        pre_rerank: Optional[list] = None,
        post_rerank: Optional[list] = None,
        index_timestamp: Optional[float] = None,
        documents_updated_timestamp: Optional[float] = None,
        extra: Optional[dict] = None,
    ):
        if not self.trace_rag:
            return
        payload = {
            "query": query,
            "retrieved": retrieved,
        }
        if ground_truth_ids is not None:
            payload["ground_truth_ids"] = ground_truth_ids
        if pre_rerank is not None:
            payload["pre_rerank"] = pre_rerank
        if post_rerank is not None:
            payload["post_rerank"] = post_rerank
        if index_timestamp is not None:
            payload["index_timestamp"] = index_timestamp
        if documents_updated_timestamp is not None:
            payload["documents_updated_timestamp"] = documents_updated_timestamp
        if extra:
            payload["extra"] = extra
        self.record_rag(payload)

    def record_rag_context(self, context_text: str):
        if not self.trace_rag:
            return
        self.record_rag({"context": context_text})

    def _patch_all(self):
        self._patcher.patch()
        self._anthropic_patcher.patch()
        self._watsonx_patcher.patch()

    def _unpatch_all(self):
        self._patcher.unpatch()
        self._anthropic_patcher.unpatch()
        self._watsonx_patcher.unpatch()

    # --- Sync context manager ---
    def __enter__(self):
        self._patch_all()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._unpatch_all()
        self._persist_and_report()

    # --- Async context manager ---
    async def __aenter__(self):
        self._patch_all()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self._unpatch_all()
        self._persist_and_report()

    # --- Internal helpers ---
    def _persist_and_report(self):
        from pathlib import Path

        if self.traces:
            try:
                trace_dir = Path(".llm_traces")
                trace_dir.mkdir(exist_ok=True)
                trace_file = trace_dir / "traces.jsonl"
                with open(trace_file, "a") as f:
                    f.write(self.traces[-1].model_dump_json() + "\n")
            except Exception:
                pass

        if self.enable_cli:
            report_data = self.report()
            if report_data:
                print_cli_report(report_data, self.debug_name or "")

    def report(self) -> Optional[Report]:
        """Returns the fully computed report for the last trace."""
        if not self.traces:
            return None

        trace = self.traces[-1]

        check_results, suggestions = run_all_checks(
            trace=trace,
            checks=self.checks,
            expected_format=self.expected_format,
            schema_keys=self.schema_keys,
            response_model=self.response_model,
        )

        latencies = [t.latency_ms for t in self.traces if t.latency_ms > 0]
        p50 = p95 = p99 = None
        if latencies:
            sorted_l = sorted(latencies)
            p50 = statistics.median(sorted_l)
            p95 = sorted_l[int(len(sorted_l) * 0.95)]
            p99 = sorted_l[int(len(sorted_l) * 0.99)]

        return Report(
            trace=trace,
            checks=check_results,
            suggestions=suggestions,
            latency_p50=p50,
            latency_p95=p95,
            latency_p99=p99,
        )

    def latency_percentiles(self) -> dict:
        """Returns latency P50/P95/P99 across all traced calls in the current session."""
        latencies = [t.latency_ms for t in self.traces if t.latency_ms > 0]
        if not latencies:
            return {"p50": None, "p95": None, "p99": None, "n": 0}
        sorted_l = sorted(latencies)
        return {
            "p50": statistics.median(sorted_l),
            "p95": sorted_l[int(len(sorted_l) * 0.95)],
            "p99": sorted_l[int(len(sorted_l) * 0.99)],
            "n": len(sorted_l),
        }


def llm_debug(
    checks: Optional[List[str]] = None,
    expected_format: Optional[str] = None,
    schema_keys: Optional[List[str]] = None,
    enable_cli: bool = True,
    debug_name: Optional[str] = None,
    redact_pii: bool = False,
    max_budget: Optional[float] = None,
    tags: Optional[List[str]] = None,
    response_model: Optional[Type] = None,
    on_budget_exceeded: Optional[Callable[[float], None]] = None,
    trace_rag: bool = False,
    conversation_id: Optional[str] = None,
    enable_cost_attribution: bool = False,
    warn_inefficient_prompts: bool = False,
    baseline: Optional[str] = None,
    drift_threshold: float = 0.3,
) -> LLMDebugger:
    """Usage: `with llm_debug() as dbg:` or `async with llm_debug() as dbg:`"""
    return LLMDebugger(
        checks=checks,
        expected_format=expected_format,
        schema_keys=schema_keys,
        enable_cli=enable_cli,
        debug_name=debug_name,
        redact_pii=redact_pii,
        max_budget=max_budget,
        tags=tags,
        response_model=response_model,
        on_budget_exceeded=on_budget_exceeded,
        trace_rag=trace_rag,
        conversation_id=conversation_id,
        enable_cost_attribution=enable_cost_attribution,
        warn_inefficient_prompts=warn_inefficient_prompts,
        baseline=baseline,
        drift_threshold=drift_threshold,
    )


def debug_llm(
    checks: Optional[List[str]] = None,
    expected_format: Optional[str] = None,
    schema_keys: Optional[List[str]] = None,
    enable_cli: bool = True,
    debug_name: Optional[str] = None,
    redact_pii: bool = False,
    max_budget: Optional[float] = None,
    tags: Optional[List[str]] = None,
    response_model: Optional[Type] = None,
    on_budget_exceeded: Optional[Callable[[float], None]] = None,
    trace_rag: bool = False,
    conversation_id: Optional[str] = None,
    enable_cost_attribution: bool = False,
    warn_inefficient_prompts: bool = False,
    baseline: Optional[str] = None,
    drift_threshold: float = 0.3,
):
    """Decorator alias for LLMDebugger"""

    def decorator(func):
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            with LLMDebugger(
                checks=checks,
                expected_format=expected_format,
                schema_keys=schema_keys,
                enable_cli=enable_cli,
                debug_name=debug_name or func.__name__,
                redact_pii=redact_pii,
                max_budget=max_budget,
                tags=tags,
                response_model=response_model,
                on_budget_exceeded=on_budget_exceeded,
                trace_rag=trace_rag,
                conversation_id=conversation_id,
                enable_cost_attribution=enable_cost_attribution,
                warn_inefficient_prompts=warn_inefficient_prompts,
                baseline=baseline,
                drift_threshold=drift_threshold,
            ) as dbg:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    raise e
        return sync_wrapper
    return decorator
