from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent import messages as msg
from agent.graph import builder
from tests.conftest import SAMPLE
from tests.fake_llm import FakeLLM, install


def _run(graph: Any, payload: Any, thread: str) -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread, "model": "fake/model"}}
    return graph.invoke(payload, config)


@pytest.fixture
def graph() -> Any:
    return builder.compile(checkpointer=InMemorySaver())


@pytest.fixture(autouse=True)
def _tmp_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def test_refuse_path(graph: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    llm = install(monkeypatch, FakeLLM(route="refuse"))
    result = _run(graph, {"messages": [("user", "מה בירת אוסטרליה?")]}, "t1")
    assert result["messages"][-1].content == msg.REFUSAL
    assert llm.calls == ["guardrail"]


def test_bad_guardrail_output_refuses(graph: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, FakeLLM(route="something else"))
    result = _run(graph, {"messages": [("user", "שלום")]}, "t2")
    assert result["messages"][-1].content == msg.REFUSAL


def test_chat_without_file(graph: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    llm = install(monkeypatch, FakeLLM(route="chat"))
    result = _run(graph, {"messages": [("user", "איך בונים תקציב חודשי?")]}, "t3")
    assert result["messages"][-1].content == "תשובה בתחום התקציב."
    assert llm.calls == ["guardrail", "chat"]


def _analyze(graph: Any, thread: str) -> dict[str, Any]:
    return _run(graph, {"messages": [("user", f'תנתח לי את הקובץ "{SAMPLE}"')]}, thread)


def test_analyze_interrupt_then_approve(graph: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    llm = install(monkeypatch, FakeLLM())
    thread = str(uuid.uuid4())
    result = _analyze(graph, thread)
    request = result["__interrupt__"][0].value
    assert request["type"] == "approval"
    assert request["action"] == "save_budget_report"
    assert request["details"]["path"] == "reports/budget_report_2026-11.md"
    assert "guardrail" not in llm.calls  # a .csv path skips the guardrail model call
    assert llm.calls.count("categorize") == 1
    report = result["report_markdown"]
    assert "דוח תקציב משפחתי – 2026-11" in report and "### המלצות" in report
    # unknown merchants were categorized by the (fake) model
    assert any(
        t["category"] == "household" and "אורנים" in t["description"]
        for t in result["transactions"]
    )

    final = _run(graph, Command(resume={"approved": True}), thread)
    saved = Path("reports/budget_report_2026-11.md")
    assert saved.is_file()
    assert saved.read_text(encoding="utf-8") == report
    assert final["messages"][-1].content == msg.REPORT_SAVED.format(path=saved.as_posix())


def test_analyze_reject(graph: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, FakeLLM())
    _analyze(graph, "rej")
    final = _run(graph, Command(resume={"approved": False}), "rej")
    assert final["messages"][-1].content == msg.REPORT_NOT_SAVED
    assert not Path("reports").exists()


def test_analyze_edited_name_stays_in_reports(graph: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, FakeLLM())
    _analyze(graph, "edit")
    _run(graph, Command(resume={"approved": True, "edited": "../../evil"}), "edit")
    assert Path("reports/evil.md").is_file()
    assert not Path("../evil.md").exists()


def test_missing_file_message(graph: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, FakeLLM())
    result = _run(graph, {"messages": [("user", "נתח את missing.csv")]}, "miss")
    assert "לא מצאתי את הקובץ" in result["messages"][-1].content
    assert "__interrupt__" not in result


def test_chat_tools_after_analysis(graph: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def chat(messages: Any) -> AIMessage:
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content=f"לפי הנתונים: {messages[-1].content}")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_category_total",
                    "id": "c1",
                    "args": {"category": "groceries", "month": "2026-11"},
                }
            ],
        )

    install(monkeypatch, FakeLLM(route="chat", chat=chat))
    _analyze(graph, "tools")
    _run(graph, Command(resume={"approved": False}), "tools")
    result = _run(graph, {"messages": [("user", "כמה הוצאנו על מזון בנובמבר?")]}, "tools")
    answer = result["messages"][-1].content
    assert answer.startswith("לפי הנתונים: מזון וסופר בחודש 2026-11:")
    assert "₪" in answer
