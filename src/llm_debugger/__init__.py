"""
LLM Debugger - Lightweight Python Debugging Toolkit for LLM Apps
"""

# We use delayed imports or import only what's available so the package initializes flawlessly.
from .core import llm_debug, debug_llm
from .models import Trace, CheckResult, Suggestion
from .auto import auto_instrument, disable_auto_instrument, is_auto_instrumented

__all__ = [
    "llm_debug",
    "debug_llm",
    "auto_instrument",
    "disable_auto_instrument",
    "is_auto_instrumented",
    "Trace",
    "CheckResult",
    "Suggestion",
]
