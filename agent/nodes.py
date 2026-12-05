"""Graph nodes. Nodes only connect the pieces: math lives in budget.py, text in messages.py
and prompts.py, the LLM client in llm.py."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from pydantic import BaseModel, ValidationError

from agent import messages as msg
from agent import prompts
from agent.budget import (
    BudgetError,
    Transaction,
    compute_summary,
    format_ils,
    read_transactions,
)
from agent.categories import Category, categorize_by_rules, label, parse_category
from agent.llm import get_llm, model_name, parse_json_object
from agent.quality import check_narrative
from agent.state import BudgetState
from agent.tools import (
    CHAT_TOOLS,
    default_report_path,
    execute_tool,
    extract_csv_path,
    safe_report_name,
    save_report_file,
    search_budget_tips,
)

log = logging.getLogger(__name__)

CATEGORIZE_BATCH = 80
MAX_TOOL_ROUNDS = 4
MAX_REPORT_ATTEMPTS = 2  # first draft + one rewrite after the evaluator's feedback
CONTEXT_MESSAGES = 6
PREVIEW_LINES = 15
# Internal model calls (routing JSON, category JSON) are not streamed to the chat UI.
# Callbacks and tracing still come from the node's context (Python >= 3.11).
INTERNAL: RunnableConfig = {"tags": ["nostream"], "run_name": "internal"}


class GuardrailDecision(BaseModel):
    route: str


class CategoryAssignment(BaseModel):
    assignments: dict[str, str]


def _last_user_text(state: BudgetState) -> str:
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            return _text(message)
    return ""


def _text(message: AnyMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return " ".join(
        part.get("text", "") if isinstance(part, dict) else str(part) for part in content
    )


# -- guardrail -----------------------------------------------------------------------------


def guardrail(state: BudgetState, config: RunnableConfig) -> dict[str, Any]:
    """Route: a .csv/.pdf path -> analyze (no LLM call); otherwise ask the model chat/refuse."""
    text = _last_user_text(state)
    path = extract_csv_path(text)
    if path:
        return {"route": "analyze", "csv_path": path}
    if not text.strip():
        return {"route": "refuse"}

    context = [
        f"{'user' if isinstance(m, HumanMessage) else 'assistant'}: {_text(m)[:300]}"
        for m in state["messages"][-CONTEXT_MESSAGES:-1]
        if isinstance(m, HumanMessage | AIMessage) and _text(m).strip()
    ]
    has_file = bool(state.get("transactions"))
    user = (
        f"File loaded: {'yes' if has_file else 'no'}\n"
        f"Earlier conversation:\n{chr(10).join(context) or '(none)'}\n\n"
        f"LATEST USER MESSAGE:\n<<<\n{text[:2000]}\n>>>"
    )
    reply = get_llm(config, temperature=0, max_tokens=50).invoke(
        [SystemMessage(prompts.GUARDRAIL), HumanMessage(user)], INTERNAL
    )
    try:
        decision = GuardrailDecision.model_validate(parse_json_object(_text(reply)) or {})
        route = decision.route.strip().lower()
    except ValidationError:
        route = "refuse"
    return {"route": route if route in ("chat", "refuse") else "refuse"}


def refuse(state: BudgetState) -> dict[str, Any]:
    """Fixed, polite refusal that explains what the agent can do."""
    return {"messages": [AIMessage(content=msg.REFUSAL)]}


# -- analysis path -------------------------------------------------------------------------


def _column_resolver(config: RunnableConfig) -> Any:
    """Model fallback for statement layouts the code could not map (agent/statement.py)."""

    def resolve(rows: list[list[str]]) -> dict[str, Any] | None:
        sample = "\n".join(
            f"{i}: " + json.dumps([c[:40] for c in row], ensure_ascii=False)
            for i, row in enumerate(rows)
        )
        reply = get_llm(config, temperature=0, max_tokens=200).invoke(
            [SystemMessage(prompts.COLUMNS), HumanMessage(sample)], INTERNAL
        )
        return parse_json_object(_text(reply))

    return resolve


def load_transactions(state: BudgetState, config: RunnableConfig) -> dict[str, Any]:
    """Read a CSV or PDF statement of any bank layout (see agent/statement.py)."""
    path = state.get("csv_path", "")
    try:
        transactions = read_transactions(path, _column_resolver(config))
    except BudgetError as exc:
        return {
            "route": "error",
            "messages": [AIMessage(content=msg.error_text(exc.code, exc.detail or path))],
        }
    return {
        "route": "analyze",
        "transactions": [t.to_state() for t in transactions],
        # a new analysis starts the evaluator loop from scratch
        "report_attempts": 0,
        "report_feedback": "",
        "report_usage": {},
    }


def categorize(state: BudgetState, config: RunnableConfig) -> dict[str, Any]:
    """Keyword rules first; one LLM call per batch of the remaining unique descriptions."""
    transactions = [Transaction.from_state(t) for t in state.get("transactions") or []]
    assigned: dict[str, str] = {}
    unknown: list[str] = []
    for t in transactions:  # t.text = description + details line (e.g. "... משכורת")
        if t.text in assigned or t.text in unknown:
            continue
        rule = categorize_by_rules(t.text, amount_is_income=t.amount > 0)
        if rule is not None:
            assigned[t.text] = rule.value
        elif t.amount > 0:
            assigned[t.text] = Category.INCOME.value
        else:
            unknown.append(t.text)

    for start in range(0, len(unknown), CATEGORIZE_BATCH):
        batch = unknown[start : start + CATEGORIZE_BATCH]
        assigned.update(_categorize_with_llm(batch, config))

    result = [
        Transaction(t.date, t.description, t.amount, assigned.get(t.text, "other"), t.details)
        for t in transactions
    ]
    return {"transactions": [t.to_state() for t in result]}


def _categorize_with_llm(descriptions: list[str], config: RunnableConfig) -> dict[str, str]:
    numbered = "\n".join(f"{i}. {d[:120]}" for i, d in enumerate(descriptions, 1))
    try:
        reply = get_llm(config, temperature=0, max_tokens=3000).invoke(
            [SystemMessage(prompts.CATEGORIZE), HumanMessage(numbered)], INTERNAL
        )
        data = CategoryAssignment(assignments=parse_json_object(_text(reply)) or {})
    except ValidationError:
        data = CategoryAssignment(assignments={})
    result: dict[str, str] = {}
    for i, description in enumerate(descriptions, 1):
        category = parse_category(str(data.assignments.get(str(i), "other")))
        if category == Category.INCOME:  # only money coming in is income
            category = Category.OTHER
        result[description] = category.value
    return result


def compute_summary_node(state: BudgetState) -> dict[str, Any]:
    """Pure Python totals; the report's numbers come from here, never from the model."""
    transactions = [Transaction.from_state(t) for t in state.get("transactions") or []]
    return {"summary": compute_summary(transactions)}


def build_report_tables(summary: dict[str, Any]) -> str:
    """The numeric part of the report, built by code."""
    month = summary["report_month"]
    current = next(m for m in summary["monthly"] if m["month"] == month)
    lines = [
        f"## דוח תקציב משפחתי – {month}",
        "",
        f"תקופת הקובץ: {', '.join(summary['months'])} · {summary['transaction_count']} תנועות",
        "",
        "### סיכום כללי",
        "",
        "| | סכום |",
        "|---|---|",
        f"| הכנסות | {format_ils(current['income'])} |",
        f"| הוצאות | {format_ils(current['expenses'])} |",
        f"| יתרה | {format_ils(current['net'])} |",
        "",
        "### הוצאות לפי קטגוריה",
        "",
        "| קטגוריה | סכום |",
        "|---|---|",
    ]
    lines += [f"| {label(c)} | {format_ils(v)} |" for c, v in current["by_category"].items()]
    if summary["top_merchants"]:
        lines += ["", "### בתי העסק הגדולים (כל התקופה)", "", "| בית עסק | סכום |", "|---|---|"]
        lines += [
            f"| {m['merchant']} | {format_ils(m['total'])} |" for m in summary["top_merchants"]
        ]
    extra = []
    for r in summary["recurring"][:5]:
        extra.append(f"- תשלום חוזר: {r['merchant']} – {format_ils(r['monthly_amount'])} בחודש")
    for a in summary["anomalies"]:
        if a["kind"] == "large_transaction":
            extra.append(
                f"- הוצאה גדולה: {a['merchant']} – {format_ils(a['amount'])} ({a['date']})"
            )
        else:
            extra.append(
                f"- {label(a['category'])} גבוה מהממוצע: {format_ils(a['amount'])} "
                f"לעומת {format_ils(a['average'])}"
            )
    if extra:
        lines += ["", "### חריגות ותשלומים חוזרים", "", *extra]
    return "\n".join(lines)


def report_facts(summary: dict[str, Any]) -> dict[str, Any]:
    """Only the report month's facts, with Hebrew labels and display-formatted money.

    The model gets nothing it could mix up (no multi-month totals) and copies amounts as
    ready-made strings, so every number in the narrative matches the tables.
    """
    month = summary["report_month"]
    current = next(m for m in summary["monthly"] if m["month"] == month)
    facts: dict[str, Any] = {
        "report_month": month,
        "income": format_ils(current["income"]),
        "expenses": format_ils(current["expenses"]),
        "balance": format_ils(current["net"]),
        "expenses_by_category": {
            label(c): format_ils(v) for c, v in current["by_category"].items()
        },
        "recurring_payments": [
            {
                "merchant": r["merchant"],
                "category": label(r["category"]),
                "monthly_amount": format_ils(r["monthly_amount"]),
            }
            for r in summary["recurring"][:5]
        ],
        "unusual": [
            {"merchant": a["merchant"], "amount": format_ils(a["amount"]), "date": a["date"]}
            if a["kind"] == "large_transaction"
            else {
                "category": label(a["category"]),
                "this_month": format_ils(a["amount"]),
                "usual_average": format_ils(a["average"]),
            }
            for a in summary["anomalies"]
        ],
    }
    if summary.get("previous_month"):
        facts["change_vs_previous_month"] = [
            {
                "category": label(c["category"]),
                "previous": format_ils(c["previous"]),
                "current": format_ils(c["current"]),
            }
            for c in summary["category_changes"][:3]
            if c["change"] > 0
        ]
    return facts


def draft_report(state: BudgetState, config: RunnableConfig) -> dict[str, Any]:
    """The model writes only the overview and recommendations, from code-computed facts.

    On a retry the evaluator's feedback is added. The call is internal (not streamed): the
    user sees the report once, after ``evaluate_report`` accepted it.
    """
    facts = report_facts(state["summary"])
    messages: list[AnyMessage] = [
        SystemMessage(prompts.REPORT),
        HumanMessage(json.dumps(facts, ensure_ascii=False)),
    ]
    feedback = state.get("report_feedback")
    if feedback:
        messages.append(HumanMessage(prompts.REPORT_RETRY.format(problems=feedback)))
    reply = get_llm(config, temperature=0.3).invoke(messages, INTERNAL)
    usage = dict(state.get("report_usage") or {})
    for key, value in (getattr(reply, "usage_metadata", None) or {}).items():
        if isinstance(value, int):
            usage[key] = usage.get(key, 0) + value
    return {
        "report_narrative": _text(reply).strip(),
        "report_attempts": state.get("report_attempts", 0) + 1,
        "report_usage": usage,
    }


def evaluate_report(state: BudgetState, config: RunnableConfig) -> dict[str, Any]:
    """Evaluator: structure + every amount must come from the facts. One retry, then a safe
    fallback (tables only), so a saved report never contains an invented number."""
    summary = state["summary"]
    narrative = state.get("report_narrative", "")
    problems = check_narrative(narrative, report_facts(summary))
    if problems and state.get("report_attempts", 1) < MAX_REPORT_ATTEMPTS:
        log.info("report rejected by evaluator: %s", problems)
        return {"route": "redraft", "report_feedback": "\n".join(f"- {p}" for p in problems)}
    if problems:
        narrative = msg.REPORT_FALLBACK
    report = f"{build_report_tables(summary)}\n\n{narrative}\n"
    loaded = msg.LOADED.format(
        count=summary["transaction_count"], months=", ".join(summary["months"])
    )
    usage = state.get("report_usage") or {}
    extra: dict[str, Any] = {}
    if usage:  # kept on the message for the platform's cost display
        extra["usage_metadata"] = {
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        }
    message = AIMessage(
        content=f"{loaded}\n\n{report}",
        response_metadata={"model_name": model_name(config)},
        **extra,
    )
    return {
        "route": "report_ok",
        "report_feedback": "",
        "report_markdown": report,
        "report_path": default_report_path(summary["report_month"]),
        "messages": [message],
    }


def approve_save(state: BudgetState) -> dict[str, Any]:
    """HITL: pause before writing to disk. Resume value: {"approved": bool, "edited": ...}."""
    path = state.get("report_path") or default_report_path(state["summary"]["report_month"])
    preview = "\n".join(state.get("report_markdown", "").splitlines()[:PREVIEW_LINES])
    decision = interrupt(
        {
            "type": "approval",
            "action": "save_budget_report",
            "details": {"title": msg.APPROVAL_TITLE, "path": path, "preview": preview},
        }
    )
    if not isinstance(decision, dict):
        decision = {"approved": bool(decision)}
    if not decision.get("approved"):
        return {"route": "rejected", "messages": [AIMessage(content=msg.REPORT_NOT_SAVED)]}
    edited = decision.get("edited")
    if isinstance(edited, dict):
        edited = edited.get("path") or edited.get("name")
    if isinstance(edited, str) and edited.strip():
        month = state["summary"]["report_month"]
        path = f"reports/{safe_report_name(edited, month)}"
    return {"route": "approved", "report_path": path}


def save_report(state: BudgetState) -> dict[str, Any]:
    """Write the approved report inside reports/."""
    month = state["summary"]["report_month"]
    path = save_report_file(state["report_markdown"], state["report_path"], month)
    return {
        "report_path": path.as_posix(),
        "messages": [AIMessage(content=msg.REPORT_SAVED.format(path=path.as_posix()))],
    }


# -- chat path -----------------------------------------------------------------------------


def _tool_rounds(state: BudgetState) -> int:
    rounds = 0
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage) and message.tool_calls:
            rounds += 1
    return rounds


def chat(state: BudgetState, config: RunnableConfig) -> dict[str, Any]:
    """Answer an in-scope question; with a loaded file the model can call query tools."""
    summary = state.get("summary") or {}
    system = prompts.CHAT
    llm = get_llm(config, temperature=0.3)
    if state.get("transactions") and summary:
        system += "\n\n" + prompts.CHAT_FILE_CONTEXT.format(
            count=summary.get("transaction_count", 0),
            months=", ".join(summary.get("months", [])),
            report_month=summary.get("report_month", ""),
        )
        tools = CHAT_TOOLS
    else:
        system += "\n\n" + msg.NO_FILE_LOADED
        tools = [search_budget_tips]  # RAG works without a file
    if _tool_rounds(state) < MAX_TOOL_ROUNDS:
        llm = llm.bind_tools(tools)  # type: ignore[assignment]
    reply = llm.invoke([SystemMessage(system), *trim_history(state["messages"])])
    return {"messages": [reply]}


def trim_history(messages: list[AnyMessage], limit: int = 20) -> list[AnyMessage]:
    """The last messages, starting at a user message so tool calls stay paired."""
    recent = list(messages[-limit:])
    while recent and not isinstance(recent[0], HumanMessage):
        recent.pop(0)
    return recent or list(messages[-1:])


def run_tools(state: BudgetState) -> dict[str, Any]:
    """Execute the tool calls of the last AI message with the data in the state."""
    last = state["messages"][-1]
    results = []
    for call in getattr(last, "tool_calls", []) or []:
        try:
            output = execute_tool(call["name"], call.get("args") or {}, dict(state))
        except Exception as exc:  # a tool error goes back to the model, not to the user
            log.warning("tool %s failed: %s", call["name"], exc)
            output = f"Tool error: {exc}"
        results.append(ToolMessage(content=output, tool_call_id=call["id"], name=call["name"]))
    return {"messages": results}


# -- routing -------------------------------------------------------------------------------


def route_after_guardrail(state: BudgetState) -> str:
    return {"analyze": "load_transactions", "chat": "chat"}.get(state.get("route", ""), "refuse")


def route_after_load(state: BudgetState) -> str:
    return "__end__" if state.get("route") == "error" else "categorize"


def route_after_evaluate(state: BudgetState) -> str:
    return "draft_report" if state.get("route") == "redraft" else "approve_save"


def route_after_approval(state: BudgetState) -> str:
    return "save_report" if state.get("route") == "approved" else "__end__"


def route_after_chat(state: BudgetState) -> str:
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else "__end__"
