from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agent import messages as msg
from agent.graph import builder
from tests.conftest import SAMPLE
from tests.fake_llm import FakeLLM, install

BAD = "### תמונת מצב\nהוצאתם 99,999.00 ₪.\n\n### המלצות\n- א\n- ב\n- ג"
GOOD = "### תמונת מצב\nטקסט.\n\n### המלצות\n- א\n- ב\n- ג"


@pytest.fixture(autouse=True)
def _tmp_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _analyze(llm: FakeLLM, monkeypatch: pytest.MonkeyPatch, thread: str) -> dict[str, Any]:
    install(monkeypatch, llm)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": thread, "model": "fake/model"}}
    return dict(graph.invoke({"messages": [("user", f'נתח את "{SAMPLE}"')]}, config))


def test_evaluator_sends_report_back_once(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLLM(reports=[BAD, GOOD])
    result = _analyze(llm, monkeypatch, "retry")
    assert llm.calls.count("report") == 2
    assert "99,999" not in result["report_markdown"]
    assert "### המלצות" in result["report_markdown"]
    assert result["__interrupt__"]  # still waits for approval


def test_evaluator_falls_back_to_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLLM(reports=[BAD, BAD])
    result = _analyze(llm, monkeypatch, "fallback")
    assert llm.calls.count("report") == 2
    assert "99,999" not in result["report_markdown"]
    assert msg.REPORT_FALLBACK in result["report_markdown"]


def test_rag_tool_without_file(monkeypatch: pytest.MonkeyPatch) -> None:
    from langchain_core.messages import AIMessage, ToolMessage

    def chat(messages: Any) -> AIMessage:
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content=f"תשובה. {messages[-1].content[:40]}")
        call = {"name": "search_budget_tips", "id": "r1", "args": {"query": "חשמל"}}
        return AIMessage(content="", tool_calls=[call])

    install(monkeypatch, FakeLLM(route="chat", chat=chat))
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "rag", "model": "fake/model"}}
    result = graph.invoke({"messages": [("user", "איך לחסוך בחשמל?")]}, config)
    assert "מקור: חיסכון בחשמל" in result["messages"][-1].content
