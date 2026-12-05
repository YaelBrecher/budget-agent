"""A scripted stand-in for the OpenRouter client: no network, no key."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage

from agent import prompts


def _system(messages: Sequence[BaseMessage]) -> str:
    first = messages[0]
    return str(first.content) if isinstance(first, SystemMessage) else ""


class FakeLLM:
    """Answers by prompt type; records every call."""

    def __init__(
        self,
        route: str = "chat",
        chat: Callable[[Sequence[BaseMessage]], AIMessage] | None = None,
        reports: list[str] | None = None,
    ) -> None:
        self.route = route
        self.chat = chat
        self.reports = list(reports or [])  # report drafts to return in order (then default)
        self.calls: list[str] = []

    def bind_tools(self, tools: Any) -> FakeLLM:
        return self

    def invoke(self, messages: Sequence[BaseMessage], config: Any = None) -> AIMessage:
        system = _system(messages)
        usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        if system == prompts.GUARDRAIL:
            self.calls.append("guardrail")
            return AIMessage(content=json.dumps({"route": self.route}), usage_metadata=usage)
        if system == prompts.CATEGORIZE:
            self.calls.append("categorize")
            count = len(str(messages[-1].content).splitlines())
            return AIMessage(
                content="```json\n"
                + json.dumps({str(i): "household" for i in range(1, count + 1)})
                + "\n```",
                usage_metadata=usage,
            )
        if system == prompts.REPORT:
            self.calls.append("report")
            default = "### תמונת מצב\nטקסט.\n\n### המלצות\n- א\n- ב\n- ג"
            text = self.reports.pop(0) if self.reports else default
            return AIMessage(content=text, usage_metadata=usage)
        self.calls.append("chat")
        if self.chat:
            return self.chat(messages)
        return AIMessage(content="תשובה בתחום התקציב.", usage_metadata=usage)


def install(monkeypatch: Any, llm: FakeLLM) -> FakeLLM:
    monkeypatch.setattr("agent.nodes.get_llm", lambda config, temperature=0.3, max_tokens=1500: llm)
    return llm
