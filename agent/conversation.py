"""Conversation summary export (CLI ``summary`` command and the desktop button) and the
LangSmith status line."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from agent import prompts
from agent.tools import REPORTS_DIR

MAX_TRANSCRIPT_CHARS = 12000


def _content(message: AnyMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


def transcript(messages: list[AnyMessage]) -> str:
    """User and assistant turns as plain text (tool calls and tool results are left out)."""
    lines = []
    for message in messages:
        text = _content(message).strip()
        if not text:
            continue
        if isinstance(message, HumanMessage):
            lines.append(f"משתמש: {text}")
        elif isinstance(message, AIMessage):
            lines.append(f"סוכן: {text}")
    return "\n\n".join(lines)


def summarize(messages: list[AnyMessage], config: dict[str, Any]) -> str:
    """A short Hebrew summary by the model; the plain transcript if the call fails."""
    from agent.llm import get_llm

    text = transcript(messages)
    if not text:
        return "השיחה ריקה."
    try:
        runnable_config = cast(RunnableConfig, config)
        reply = get_llm(runnable_config, temperature=0, max_tokens=700).invoke(
            [SystemMessage(prompts.SUMMARY), HumanMessage(text[-MAX_TRANSCRIPT_CHARS:])],
            runnable_config,
        )
        return _content(reply).strip() or text
    except Exception:  # export still works offline / without credit
        return text


def export_summary(
    messages: list[AnyMessage],
    config: dict[str, Any],
    usage_line: str = "",
    folder: Path = REPORTS_DIR,
) -> Path:
    """Write ``reports/conversation_summary_<timestamp>.txt`` and return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    path = folder / f"conversation_summary_{now:%Y%m%d_%H%M%S}.txt"
    parts = [
        "Family Budget Manager – תקציר שיחה",
        f"תאריך: {now:%Y-%m-%d %H:%M}",
        "",
        summarize(messages, config),
    ]
    if usage_line:
        parts += ["", f"שימוש ועלות: {usage_line}"]
    parts += ["", "-" * 40, "תמליל מלא", "-" * 40, transcript(messages)]
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return path


def langsmith_status() -> str:
    """'on (project X)' when tracing is enabled and a key is set, else 'off'."""
    enabled = os.environ.get("LANGSMITH_TRACING", "").lower() in ("1", "true", "yes")
    if enabled and os.environ.get("LANGSMITH_API_KEY"):
        return f"on (project {os.environ.get('LANGSMITH_PROJECT', 'default')})"
    return "off"
