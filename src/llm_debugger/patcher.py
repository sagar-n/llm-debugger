import time
import copy
import os
from typing import Optional, Any, List, Callable
from .models import Trace
import uuid

from .pricing import calculate_cost
from .pii import redact_messages


class BudgetExceededError(Exception):
    pass


class OpenAIPatcher:
    """Monkey-patches the OpenAI sync and async clients to intercept all chat completions."""
    
    def __init__(
        self,
        trace_collection: List[Trace],
        redact_pii: bool = False,
        max_budget: Optional[float] = None,
        debugger_instance=None,
        tags: Optional[List[str]] = None,
        on_budget_exceeded: Optional[Callable[[float], None]] = None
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

    def _handle_budget_exceeded(self):
        """Either call the user-supplied callback or raise BudgetExceededError."""
        current_cost = self.debugger_instance.total_cost if self.debugger_instance else 0.0
        if self.on_budget_exceeded:
            self.on_budget_exceeded(current_cost)
        else:
            raise BudgetExceededError(
                f"Budget of ${self.max_budget} exceeded. Current cost: ${current_cost:.4f}"
            )

    def _scan_env_secrets(self, messages: List[dict]) -> List[str]:
        """Check if any environment variable values appear verbatim in prompt messages."""
        triggered = []
        full_text = " ".join(m.get("content", "") for m in messages if isinstance(m.get("content"), str))
        # Only scan env vars that look like secrets
        secret_prefixes = ("KEY", "SECRET", "TOKEN", "PASSWORD", "API", "AUTH", "CREDENTIAL")
        for key, val in os.environ.items():
            if any(p in key.upper() for p in secret_prefixes) and val and len(val) > 8:
                if val in full_text:
                    triggered.append(f"ENV:{key}")
        return triggered

    def patch(self):
        try:
            from openai.resources.chat.completions import Completions
        except ImportError:
            return

        if self._patched:
            return

        self._original_create = Completions.create

        def patched_create(self_obj, *args, **kwargs) -> Any:
            if self.max_budget is not None and self.debugger_instance and self.debugger_instance.total_cost >= self.max_budget:
                self._handle_budget_exceeded()

            pii_triggered = []
            if self.redact_pii and "messages" in kwargs:
                safe_msgs, pii_triggered = redact_messages(kwargs["messages"])
                kwargs["messages"] = safe_msgs
                # Additionally scan env secrets
                env_leaks = self._scan_env_secrets(kwargs["messages"])
                pii_triggered.extend(env_leaks)

            trace_id = uuid.uuid4()
            start_time = time.time()

            trace = Trace(
                trace_id=trace_id,
                start_time=start_time,
                model_name=kwargs.get("model", "unknown"),
                request_parameters={k: v for k, v in kwargs.items() if k not in ["messages", "model"]},
                messages=copy.deepcopy(kwargs.get("messages", [])),
                pii_redacted=pii_triggered,
                tags=list(self.tags),
                rag=copy.deepcopy(self.debugger_instance._consume_pending_rag()) if self.debugger_instance else {},
                conversation_id=self.debugger_instance.conversation_id if self.debugger_instance else None,
            )

            try:
                response = self._original_create(self_obj, *args, **kwargs)

                trace.end_time = time.time()
                trace.latency_ms = (trace.end_time - trace.start_time) * 1000

                if hasattr(response, "choices") and response.choices:
                    choice = response.choices[0]
                    if hasattr(choice, "message") and hasattr(choice.message, "content"):
                        trace.response_text = choice.message.content

                if hasattr(response, "usage") and response.usage:
                    usage_dict = {}
                    if hasattr(response.usage, "prompt_tokens"):
                        usage_dict["prompt_tokens"] = response.usage.prompt_tokens
                    if hasattr(response.usage, "completion_tokens"):
                        usage_dict["completion_tokens"] = response.usage.completion_tokens
                    if hasattr(response.usage, "total_tokens"):
                        usage_dict["total_tokens"] = response.usage.total_tokens
                    trace.usage = usage_dict

                    c = calculate_cost(trace.model_name, usage_dict.get("prompt_tokens", 0), usage_dict.get("completion_tokens", 0))
                    trace.cost = c
                    if self.debugger_instance:
                        self.debugger_instance.total_cost += c
                if self.debugger_instance:
                    self.debugger_instance._evaluate_trace(trace)

                self.trace_collection.append(trace)
                return response

            except BudgetExceededError:
                raise
            except Exception as e:
                trace.end_time = time.time()
                trace.latency_ms = (trace.end_time - trace.start_time) * 1000
                trace.error = str(e)
                if self.debugger_instance:
                    self.debugger_instance._evaluate_trace(trace)
                self.trace_collection.append(trace)
                raise e

        Completions.create = patched_create

        # Async patch
        try:
            from openai.resources.chat.completions import AsyncCompletions
            self._original_acreate = AsyncCompletions.create

            async def patched_acreate(self_obj, *args, **kwargs) -> Any:
                if self.max_budget is not None and self.debugger_instance and self.debugger_instance.total_cost >= self.max_budget:
                    self._handle_budget_exceeded()

                pii_triggered = []
                if self.redact_pii and "messages" in kwargs:
                    safe_msgs, pii_triggered = redact_messages(kwargs["messages"])
                    kwargs["messages"] = safe_msgs
                    env_leaks = self._scan_env_secrets(kwargs["messages"])
                    pii_triggered.extend(env_leaks)

                trace_id = uuid.uuid4()
                start_time = time.time()
                trace = Trace(
                    trace_id=trace_id,
                    start_time=start_time,
                    model_name=kwargs.get("model", "unknown"),
                    request_parameters={k: v for k, v in kwargs.items() if k not in ["messages", "model"]},
                    messages=copy.deepcopy(kwargs.get("messages", [])),
                    pii_redacted=pii_triggered,
                    tags=list(self.tags),
                    rag=copy.deepcopy(self.debugger_instance._consume_pending_rag()) if self.debugger_instance else {},
                    conversation_id=self.debugger_instance.conversation_id if self.debugger_instance else None,
                )

                try:
                    response = await self._original_acreate(self_obj, *args, **kwargs)
                    trace.end_time = time.time()
                    trace.latency_ms = (trace.end_time - trace.start_time) * 1000
                    if hasattr(response, "choices") and response.choices:
                        choice = response.choices[0]
                        if hasattr(choice, "message") and hasattr(choice.message, "content"):
                            trace.response_text = choice.message.content
                    if hasattr(response, "usage") and response.usage:
                        usage_dict = {}
                        if hasattr(response.usage, "prompt_tokens"):
                            usage_dict["prompt_tokens"] = response.usage.prompt_tokens
                        if hasattr(response.usage, "completion_tokens"):
                            usage_dict["completion_tokens"] = response.usage.completion_tokens
                        if hasattr(response.usage, "total_tokens"):
                            usage_dict["total_tokens"] = response.usage.total_tokens
                        trace.usage = usage_dict
                        c = calculate_cost(trace.model_name, usage_dict.get("prompt_tokens", 0), usage_dict.get("completion_tokens", 0))
                        trace.cost = c
                        if self.debugger_instance:
                            self.debugger_instance.total_cost += c
                    if self.debugger_instance:
                        self.debugger_instance._evaluate_trace(trace)
                            
                    self.trace_collection.append(trace)
                    return response

                except BudgetExceededError:
                    raise
                except Exception as e:
                    trace.end_time = time.time()
                    trace.latency_ms = (trace.end_time - trace.start_time) * 1000
                    trace.error = str(e)
                    if self.debugger_instance:
                        self.debugger_instance._evaluate_trace(trace)
                    self.trace_collection.append(trace)
                    raise e

            AsyncCompletions.create = patched_acreate
        except (ImportError, AttributeError):
            pass  # Async client not available, skip

        self._patched = True

    def unpatch(self):
        try:
            from openai.resources.chat.completions import Completions
            if self._patched and self._original_create:
                Completions.create = self._original_create
        except ImportError:
            pass

        try:
            from openai.resources.chat.completions import AsyncCompletions
            if self._patched and self._original_acreate:
                AsyncCompletions.create = self._original_acreate
        except (ImportError, AttributeError):
            pass

        self._patched = False
