"""
Patcher for Anthropic's Python SDK (claude-* models).
Patches anthropic.resources.messages.Messages.create (sync)
and anthropic.resources.messages.AsyncMessages.create (async).
"""
import time
import copy
import uuid
from typing import Optional, List, Callable, Any

from .models import Trace
from .pricing import calculate_cost


class AnthropicPatcher:
    """Patches the Anthropic SDK to intercept Messages.create calls."""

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
        self._original_create = None
        self._original_acreate = None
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

    def _maybe_redact(self, messages: list) -> tuple:
        if not self.redact_pii:
            return messages, []
        from .pii import redact_messages
        return redact_messages(messages)

    def _make_trace(self, kwargs: dict, pii_triggered: list, start_time: float) -> Trace:
        msgs = copy.deepcopy(kwargs.get("messages", []))
        return Trace(
            trace_id=uuid.uuid4(),
            start_time=start_time,
            model_name=kwargs.get("model", "unknown"),
            request_parameters={k: v for k, v in kwargs.items() if k not in ["messages", "model"]},
            messages=msgs,
            pii_redacted=pii_triggered,
            tags=list(self.tags),
            rag=copy.deepcopy(self.debugger_instance._consume_pending_rag()) if self.debugger_instance else {},
            conversation_id=self.debugger_instance.conversation_id if self.debugger_instance else None,
        )

    def _finalize_trace(self, trace: Trace, response: Any):
        trace.end_time = time.time()
        trace.latency_ms = (trace.end_time - trace.start_time) * 1000

        # Extract text from Anthropic ContentBlock list
        if hasattr(response, "content") and response.content:
            parts = [block.text for block in response.content if hasattr(block, "text")]
            trace.response_text = "".join(parts)

        # Token usage (Anthropic uses input_tokens / output_tokens)
        if hasattr(response, "usage") and response.usage:
            usage = response.usage
            prompt_tokens = getattr(usage, "input_tokens", 0)
            completion_tokens = getattr(usage, "output_tokens", 0)
            trace.usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
            cost = calculate_cost(trace.model_name, prompt_tokens, completion_tokens)
            trace.cost = cost
            if self.debugger_instance:
                self.debugger_instance.total_cost += cost
        if self.debugger_instance:
            self.debugger_instance._evaluate_trace(trace)

        self.trace_collection.append(trace)

    def patch(self):
        try:
            import anthropic
        except ImportError:
            return  # SDK not installed, skip silently

        if self._patched:
            return

        try:
            Messages = anthropic.resources.messages.Messages
            self._original_create = Messages.create

            patcher_self = self

            def patched_create(self_obj, *args, **kwargs) -> Any:
                patcher_self._check_budget()
                msgs, pii_triggered = patcher_self._maybe_redact(kwargs.get("messages", []))
                if pii_triggered:
                    kwargs["messages"] = msgs
                start_time = time.time()
                trace = patcher_self._make_trace(kwargs, pii_triggered, start_time)
                try:
                    response = patcher_self._original_create(self_obj, *args, **kwargs)
                    patcher_self._finalize_trace(trace, response)
                    return response
                except Exception as e:
                    trace.end_time = time.time()
                    trace.error = str(e)
                    if patcher_self.debugger_instance:
                        patcher_self.debugger_instance._evaluate_trace(trace)
                    patcher_self.trace_collection.append(trace)
                    raise

            Messages.create = patched_create
        except AttributeError:
            pass

        # Async patch
        try:
            AsyncMessages = anthropic.resources.messages.AsyncMessages
            self._original_acreate = AsyncMessages.create

            async def patched_acreate(self_obj, *args, **kwargs) -> Any:
                patcher_self._check_budget()
                msgs, pii_triggered = patcher_self._maybe_redact(kwargs.get("messages", []))
                if pii_triggered:
                    kwargs["messages"] = msgs
                start_time = time.time()
                trace = patcher_self._make_trace(kwargs, pii_triggered, start_time)
                try:
                    response = await patcher_self._original_acreate(self_obj, *args, **kwargs)
                    patcher_self._finalize_trace(trace, response)
                    return response
                except Exception as e:
                    trace.end_time = time.time()
                    trace.latency_ms = (trace.end_time - trace.start_time) * 1000
                    trace.error = str(e)
                    if patcher_self.debugger_instance:
                        patcher_self.debugger_instance._evaluate_trace(trace)
                    patcher_self.trace_collection.append(trace)
                    raise

            AsyncMessages.create = patched_acreate
        except AttributeError:
            pass

        self._patched = True

    def unpatch(self):
        try:
            import anthropic
            if self._patched and self._original_create:
                anthropic.resources.messages.Messages.create = self._original_create
            if self._patched and self._original_acreate:
                anthropic.resources.messages.AsyncMessages.create = self._original_acreate
        except (ImportError, AttributeError):
            pass
        self._patched = False
