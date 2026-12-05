"""Graph state. Every field is JSON-serialisable (the platform server checkpoints it)."""

from __future__ import annotations

from typing import Any

from langgraph.graph import MessagesState


class BudgetState(MessagesState, total=False):
    """Conversation messages plus the loaded file and the report being prepared."""

    route: str  # analyze | chat | refuse | error | redraft | report_ok | approved | rejected
    csv_path: str
    transactions: list[dict[str, Any]]
    summary: dict[str, Any]
    report_narrative: str  # model-written part, checked by evaluate_report
    report_attempts: int
    report_feedback: str  # evaluator problems sent back to draft_report
    report_usage: dict[str, int]
    report_markdown: str
    report_path: str
