"""
Patcher for IBM Watsonx.ai Python SDK (ibm-watsonx-ai).

Patches ModelInference.generate_text() and generate_text_stream() so that
Watsonx calls are captured exactly like OpenAI/Claude calls.

IBM Watsonx.ai SDK: https://ibm.github.io/watson-machine-learning-py-client/
Package: pip install ibm-watsonx-ai
"""
import time
import copy
import uuid
from typing import Optional, List, Callable, Any

from .models import Trace
from .pricing import calculate_cost


class WatsonxPatcher:
    """Patches ibm_watsonx_ai.foundation_models.ModelInference to intercept generate_text calls."""

    def __init__(
        self,
        trace_collection: List[Trace],
        redact_pii: bool = False,
        max_budget: Optional[float] = None,
        debugger_instance=None,
        tags: Optional[List[str]] = None,
        on_budget_exceeded: Optional[Callable[[float], None]] = None,
    ):
        self.trace_collection = trace_collection
        self.redact_pii = redact_pii
        self.max_budget = max_budget
        self.debugger_instance = debugger_instance
        self.tags = tags or []
        self.on_budget_exceeded = on_budget_exceeded
        self._original_generate_text = None
        self._original_generate = None
        self._patched = False

    def _check_budget(self):
        if self.max_budget is None or not self.debugger_instance:
            return
        if self.debugger_instance.total_cost >= self.max_budget:
            cost = self.debugger_instance.total_cost
            if self.on_budget_exceeded:
                self.on_budget_exceeded(cost)
            else:
                from .patcher import BudgetExceededError
                raise BudgetExceededError(
                    f"Budget of ${self.max_budget} exceeded. Current cost: ${cost:.4f}"
                )

    def _prompt_to_messages(self, prompt) -> List[dict]:
        """Normalize Watsonx prompt (str or list) into the standard messages list format."""
        if isinstance(prompt, str):
            return [{"role": "user", "content": prompt}]
        if isinstance(prompt, list):
            # Could be list of dicts (chat) or list of str (batch)
            result = []
            for item in prompt:
                if isinstance(item, dict):
                    result.append(item)
                elif isinstance(item, str):
                    result.append({"role": "user", "content": item})
            return result
        return [{"role": "user", "content": str(prompt)}]

    def _finalize_trace(self, trace: Trace, response: Any, model_id: str):
        trace.end_time = time.time()
        trace.latency_ms = (trace.end_time - trace.start_time) * 1000

        # Watsonx generate_text returns a plain string or a dict
        if isinstance(response, str):
            trace.response_text = response
            # No token info in plain-string mode
        elif isinstance(response, dict):
            results = response.get("results", [])
            if results:
                trace.response_text = results[0].get("generated_text", "")
                gen_tokens = results[0].get("generated_token_count", 0)
                input_tokens = results[0].get("input_token_count", 0)
                trace.usage = {
                    "prompt_tokens": input_tokens,
                    "completion_tokens": gen_tokens,
                    "total_tokens": input_tokens + gen_tokens,
                }
                cost = calculate_cost(model_id, input_tokens, gen_tokens)
                trace.cost = cost
                if self.debugger_instance:
                    self.debugger_instance.total_cost += cost
        if self.debugger_instance:
            self.debugger_instance._evaluate_trace(trace)

        self.trace_collection.append(trace)

    def patch(self):
        try:
            from ibm_watsonx_ai.foundation_models import ModelInference
        except ImportError:
            return  # SDK not installed, skip silently

        if self._patched:
            return

        patcher_self = self

        # Patch generate_text (returns str or dict depending on raw_response flag)
        self._original_generate_text = ModelInference.generate_text

        def patched_generate_text(self_obj, prompt=None, params=None, **kwargs):
            patcher_self._check_budget()
            model_id = getattr(self_obj, "model_id", "watsonx-unknown")
            messages = patcher_self._prompt_to_messages(prompt)

            if patcher_self.redact_pii:
                try:
                    from .pii import redact_messages
                    messages, pii_triggered = redact_messages(messages)
                    # Rebuild prompt string from redacted messages
                    prompt = messages[0]["content"] if messages else prompt
                except Exception:
                    pii_triggered = []
            else:
                pii_triggered = []

            trace = Trace(
                trace_id=uuid.uuid4(),
                start_time=time.time(),
                model_name=model_id,
                request_parameters=params or {},
                messages=messages,
                pii_redacted=pii_triggered,
                tags=list(patcher_self.tags),
                rag=copy.deepcopy(patcher_self.debugger_instance._consume_pending_rag()) if patcher_self.debugger_instance else {},
                conversation_id=patcher_self.debugger_instance.conversation_id if patcher_self.debugger_instance else None,
            )
            try:
                response = patcher_self._original_generate_text(self_obj, prompt=prompt, params=params, **kwargs)
                patcher_self._finalize_trace(trace, response, model_id)
                return response
            except Exception as e:
                trace.end_time = time.time()
                trace.latency_ms = (trace.end_time - trace.start_time) * 1000
                trace.error = str(e)
                if patcher_self.debugger_instance:
                    patcher_self.debugger_instance._evaluate_trace(trace)
                patcher_self.trace_collection.append(trace)
                raise

        ModelInference.generate_text = patched_generate_text

        # Also patch generate() which returns the raw dict (with token info)
        try:
            self._original_generate = ModelInference.generate

            def patched_generate(self_obj, prompt=None, params=None, **kwargs):
                patcher_self._check_budget()
                model_id = getattr(self_obj, "model_id", "watsonx-unknown")
                messages = patcher_self._prompt_to_messages(prompt)
                trace = Trace(
                    trace_id=uuid.uuid4(),
                    start_time=time.time(),
                    model_name=model_id,
                    request_parameters=params or {},
                    messages=messages,
                    tags=list(patcher_self.tags),
                    rag=copy.deepcopy(patcher_self.debugger_instance._consume_pending_rag()) if patcher_self.debugger_instance else {},
                    conversation_id=patcher_self.debugger_instance.conversation_id if patcher_self.debugger_instance else None,
                )
                try:
                    response = patcher_self._original_generate(self_obj, prompt=prompt, params=params, **kwargs)
                    patcher_self._finalize_trace(trace, response, model_id)
                    return response
                except Exception as e:
                    trace.end_time = time.time()
                    trace.latency_ms = (trace.end_time - trace.start_time) * 1000
                    trace.error = str(e)
                    if patcher_self.debugger_instance:
                        patcher_self.debugger_instance._evaluate_trace(trace)
                    patcher_self.trace_collection.append(trace)
                    raise

            ModelInference.generate = patched_generate
        except AttributeError:
            pass

        self._patched = True

    def unpatch(self):
        try:
            from ibm_watsonx_ai.foundation_models import ModelInference
            if self._patched and self._original_generate_text:
                ModelInference.generate_text = self._original_generate_text
            if self._patched and self._original_generate:
                ModelInference.generate = self._original_generate
        except (ImportError, AttributeError):
            pass
        self._patched = False
