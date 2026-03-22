import re
from typing import Dict, List, Any, Tuple

# Simple regexes for MVP
PII_PATTERNS = {
    "OPENAI_KEY": r"(sk-[a-zA-Z0-9]{32,})",
    "AWS_KEY": r"(AKIA[0-9A-Z]{16})",
    "SSN": r"(\b\d{3}-\d{2}-\d{4}\b)"
}

def redact_string(text: str) -> Tuple[str, List[str]]:
    """Redacts PII from a string, returning the redacted string and a list of triggered policy names."""
    if not text:
        return text, []
    triggered = []
    for policy_name, pattern in PII_PATTERNS.items():
        if re.search(pattern, text):
            text = re.sub(pattern, "**REDACTED**", text)
            triggered.append(policy_name)
    return text, triggered

def redact_messages(messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Redacts a list of message dicts in-place (if possible) or returns a new safe list."""
    triggered_all = set()
    safe_messages = []
    for m in messages:
        safe_m = dict(m)
        if isinstance(safe_m.get("content"), str):
            safe_text, triggered = redact_string(safe_m["content"])
            safe_m["content"] = safe_text
            triggered_all.update(triggered)
        safe_messages.append(safe_m)
    return safe_messages, list(triggered_all)
