from pydantic import BaseModel, Field
from typing import Literal, Optional, List, Any
from uuid import UUID


class CheckResult(BaseModel):
    name: str
    status: Literal["PASS", "WARN", "FAIL"]
    score: Optional[float] = None
    message: str
    details: dict = Field(default_factory=dict)


class Suggestion(BaseModel):
    source_check: str
    title: str
    description: str
    patch_prompt_snippet: Optional[str] = None
    config_changes: Optional[dict] = None


class Trace(BaseModel):
    trace_id: UUID
    start_time: float
    end_time: float = 0.0
    latency_ms: float = 0.0
    model_name: str
    request_parameters: dict = Field(default_factory=dict)
    messages: list[dict] = Field(default_factory=list)
    prompt: Optional[str] = None
    response_text: Optional[str] = None
    usage: dict = Field(default_factory=dict)
    cost: float = 0.0
    pii_redacted: list[str] = Field(default_factory=list)
    error: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    token_window_utilization: Optional[float] = None
    rag: dict = Field(default_factory=dict)
    conversation_id: Optional[str] = None
    inefficient_prompt: bool = False
    token_waste_analysis: Optional[str] = None
    drift_score: Optional[float] = None
    drift_alert: bool = False

    def render_prompt(self) -> str:
        """Pretty-print the assembled messages list for easy reading in logs."""
        if not self.messages:
            return self.prompt or "(no prompt captured)"

        lines = []
        for msg in self.messages:
            role = msg.get("role", "unknown").upper()
            content = msg.get("content", "")
            lines.append(f"[{role}]\n{content}")
        return "\n\n".join(lines)


class Report(BaseModel):
    trace: Trace
    checks: list[CheckResult] = Field(default_factory=list)
    suggestions: list[Suggestion] = Field(default_factory=list)
    # Session-level latency tracking (populated by LLMDebugger)
    latency_p50: Optional[float] = None
    latency_p95: Optional[float] = None
    latency_p99: Optional[float] = None
