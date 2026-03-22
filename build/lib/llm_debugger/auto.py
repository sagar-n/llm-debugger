from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .langchain import LLMDebuggerCallbackHandler


@dataclass
class _AutoState:
    patched: bool = False
    options: dict[str, Any] | None = None
    handler: LLMDebuggerCallbackHandler | None = None
    sync_originals: dict[tuple[str, str], Callable[..., Any]] | None = None
    async_originals: dict[tuple[str, str], Callable[..., Any]] | None = None
    manager_originals: list[tuple[Any, str, Any]] | None = None


_STATE = _AutoState()


def _has_debugger_handler(callbacks: Any) -> bool:
    if callbacks is None:
        return False

    handlers = []
    if hasattr(callbacks, "handlers"):
        handlers.extend(getattr(callbacks, "handlers", []))
        handlers.extend(getattr(callbacks, "inheritable_handlers", []))
    elif isinstance(callbacks, (list, tuple)):
        handlers.extend(callbacks)
    else:
        handlers.append(callbacks)

    return any(isinstance(handler, LLMDebuggerCallbackHandler) for handler in handlers)


def _inject_handler(callbacks: Any) -> Any:
    if _has_debugger_handler(callbacks):
        return callbacks

    if _STATE.handler is None:
        _STATE.handler = LLMDebuggerCallbackHandler(**(_STATE.options or {}))
    handler = _STATE.handler

    if callbacks is None:
        return [handler]

    if hasattr(callbacks, "copy") and hasattr(callbacks, "add_handler"):
        manager = callbacks.copy()
        manager.add_handler(handler, inherit=True)
        return manager

    if isinstance(callbacks, tuple):
        return [*callbacks, handler]

    if isinstance(callbacks, list):
        return [*callbacks, handler]

    return [callbacks, handler]


def _patch_helper(module: Any, attr: str, original_store: dict[tuple[str, str], Callable[..., Any]]):
    key = (module.__name__, attr)
    if key in original_store:
        return

    original = getattr(module, attr)
    original_store[key] = original

    def wrapped(config):
        cfg = dict(config) if config is not None else {}
        cfg["callbacks"] = _inject_handler(cfg.get("callbacks"))
        return original(cfg)

    setattr(module, attr, wrapped)


def _patch_manager_config(manager_cls: Any, original_store: list[tuple[Any, str, Any]]):
    original = manager_cls.__dict__["configure"]
    original_store.append((manager_cls, "configure", original))

    def wrapped(
        cls,
        inheritable_callbacks=None,
        local_callbacks=None,
        verbose=False,
        inheritable_tags=None,
        local_tags=None,
        inheritable_metadata=None,
        local_metadata=None,
    ):
        if not (_has_debugger_handler(inheritable_callbacks) or _has_debugger_handler(local_callbacks)):
            inheritable_callbacks = _inject_handler(inheritable_callbacks)

        bound_original = original.__get__(None, cls)
        return bound_original(
            inheritable_callbacks=inheritable_callbacks,
            local_callbacks=local_callbacks,
            verbose=verbose,
            inheritable_tags=inheritable_tags,
            local_tags=local_tags,
            inheritable_metadata=inheritable_metadata,
            local_metadata=local_metadata,
        )

    setattr(manager_cls, "configure", classmethod(wrapped))


def auto_instrument(**kwargs: Any) -> None:
    """Enable zero-config LangChain tracing for invoke()/ainvoke() calls."""
    if _STATE.patched:
        if kwargs:
            _STATE.options = dict(kwargs)
            _STATE.handler = LLMDebuggerCallbackHandler(**_STATE.options)
        return

    try:
        from langchain_core.runnables import base as runnable_base
        from langchain_core.runnables import config as runnable_config
    except ImportError as exc:
        raise ImportError(
            "LangChain auto instrumentation requires `langchain-core` to be installed."
        ) from exc

    _STATE.options = dict(kwargs)
    _STATE.handler = LLMDebuggerCallbackHandler(**_STATE.options)
    _STATE.sync_originals = {}
    _STATE.async_originals = {}
    _STATE.manager_originals = []

    for module, attr in (
        (runnable_config, "get_callback_manager_for_config"),
        (runnable_base, "get_callback_manager_for_config"),
        (runnable_config, "get_async_callback_manager_for_config"),
        (runnable_base, "get_async_callback_manager_for_config"),
    ):
        _patch_helper(module, attr, _STATE.sync_originals)

    from langchain_core.callbacks.manager import AsyncCallbackManager, CallbackManager

    _patch_manager_config(CallbackManager, _STATE.manager_originals)
    _patch_manager_config(AsyncCallbackManager, _STATE.manager_originals)

    _STATE.patched = True


def disable_auto_instrument() -> None:
    """Restore LangChain callback-manager helpers to their original state."""
    if not _STATE.patched:
        return

    for store in (_STATE.sync_originals or {}, _STATE.async_originals or {}):
        for (module_name, attr), original in store.items():
            module = __import__(module_name, fromlist=[attr])
            setattr(module, attr, original)

    for obj, attr, original in _STATE.manager_originals or []:
        setattr(obj, attr, original)

    _STATE.patched = False
    _STATE.options = None
    _STATE.handler = None
    _STATE.sync_originals = None
    _STATE.async_originals = None
    _STATE.manager_originals = None


def is_auto_instrumented() -> bool:
    return _STATE.patched
