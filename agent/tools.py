"""Agent tools.

* Plain functions used by the analysis nodes: load, save.
* RAG tool ``search_budget_tips`` over the guides in knowledge.py (works without a file).
* Query tools for the chat node. They are declared with ``@tool`` (so the model sees their
  schema and the app shows "מפעיל כלי: X") and executed by ``run_tools`` with the loaded
  transactions taken from the graph state.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, tool

from agent.budget import Transaction, filter_transactions, format_ils
from agent.categories import Category, label
from agent.rag import search_tips

REPORTS_DIR = Path("reports")
MAX_LISTED = 15
_SAFE_NAME = re.compile(r"[^\w\-. ]", re.UNICODE)


# -- file helpers --------------------------------------------------------------------------

_PATH = re.compile(r"""["']([^"'\n]+?\.(?:csv|pdf))["']|(\S+?\.(?:csv|pdf))\b""", re.IGNORECASE)


def extract_csv_path(text: str, base: Path | None = None) -> str | None:
    """Find a .csv or .pdf statement path in a free-text message.

    Supports quoted paths, unquoted paths and unquoted paths with spaces (Windows folders
    like "My Documents"): for an unquoted match we also try longer candidates that start at
    earlier spaces and keep the longest one that exists on disk.
    """
    base = base or Path.cwd()
    for match in _PATH.finditer(text or ""):
        if match.group(1):
            return match.group(1).strip()
        end = match.end(2)
        line_start = text.rfind("\n", 0, end) + 1
        starts = [line_start] + [
            i + 1 for i, ch in enumerate(text[line_start:end], line_start) if ch == " "
        ]
        for start in sorted(set(starts)):
            candidate = text[start:end].strip()
            path = Path(candidate)
            if not path.is_absolute():
                path = base / path
            if candidate and path.is_file():
                return candidate
        return match.group(2)
    return None


def safe_report_name(name: str, month: str) -> str:
    """A file name inside reports/: no folders, only safe characters, always .md."""
    stem = Path(name.strip().replace("\\", "/")).name if name else ""
    stem = _SAFE_NAME.sub("_", stem).strip(" .")
    if not stem:
        stem = f"budget_report_{month}"
    if not stem.lower().endswith(".md"):
        stem += ".md"
    return stem


def default_report_path(month: str) -> str:
    return (REPORTS_DIR / f"budget_report_{month}.md").as_posix()


def save_report_file(markdown: str, file_name: str, month: str) -> Path:
    """Write the report inside reports/ (never outside, whatever name was given)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / safe_report_name(file_name, month)
    path.write_text(markdown, encoding="utf-8")
    return path


# -- chat query tools ----------------------------------------------------------------------


@tool
def get_category_total(category: str, month: str = "") -> str:
    """Total spent in one category. category: a category id (e.g. groceries).
    month: YYYY-MM, or empty for all months in the file."""
    raise NotImplementedError  # executed by run_tools with the loaded data


@tool
def list_transactions(category: str = "", month: str = "", text: str = "") -> str:
    """List transactions filtered by category id, month (YYYY-MM) and/or text in the
    description. Returns up to 15 rows, largest expenses first."""
    raise NotImplementedError


@tool
def get_monthly_overview(month: str = "") -> str:
    """Income, expenses, net and spending per category for one month (YYYY-MM),
    or for every month when empty."""
    raise NotImplementedError


@tool
def get_recurring_and_anomalies() -> str:
    """Recurring payments (subscriptions, fixed bills) and unusual expenses in the file."""
    raise NotImplementedError


@tool
def search_budget_tips(query: str) -> str:
    """RAG: search the agent's guides on household budgeting and saving (budget methods,
    emergency fund, groceries, electricity, phone, subscriptions, transport, overdraft, kids
    and money). Use it for advice questions; answer from the passages and name the source."""
    raise NotImplementedError


FILE_TOOLS: list[BaseTool] = [
    get_category_total,
    list_transactions,
    get_monthly_overview,
    get_recurring_and_anomalies,
]
CHAT_TOOLS: list[BaseTool] = [*FILE_TOOLS, search_budget_tips]


def _category_id(value: str) -> str:
    value = (value or "").strip().lower()
    for category in Category:
        if value in (category.value, label(category.value)):
            return category.value
    return value


def _total(transactions: list[Transaction], category: str, month: str) -> str:
    category = _category_id(category)
    rows = filter_transactions(transactions, category=category, month=month or None)
    total = sum((-t.amount for t in rows), Decimal(0))
    if category == Category.INCOME.value:
        total = -total
    where = f"בחודש {month}" if month else "בכל התקופה"
    return f"{label(category)} {where}: {format_ils(total)} ({len(rows)} תנועות)"


def _list(transactions: list[Transaction], category: str, month: str, text: str) -> str:
    rows = filter_transactions(
        transactions, category=_category_id(category) or None, month=month or None, text=text
    )
    if not rows:
        return "לא נמצאו תנועות מתאימות."
    rows = sorted(rows, key=lambda t: t.amount)[:MAX_LISTED]
    lines = [
        f"{t.date} | {t.description} | {label(t.category)} | {format_ils(t.amount)}" for t in rows
    ]
    return "\n".join(lines)


def _overview(summary: dict[str, Any], month: str) -> str:
    months = [m for m in summary.get("monthly", []) if not month or m["month"] == month]
    if not months:
        return f"אין נתונים לחודש {month}. החודשים בקובץ: {', '.join(summary.get('months', []))}"
    parts = []
    for m in months:
        cats = ", ".join(f"{label(c)} {format_ils(v)}" for c, v in m["by_category"].items())
        parts.append(
            f"{m['month']}: הכנסות {format_ils(m['income'])}, הוצאות {format_ils(m['expenses'])}, "
            f"יתרה {format_ils(m['net'])}. לפי קטגוריה: {cats}"
        )
    return "\n".join(parts)


def _recurring(summary: dict[str, Any]) -> str:
    lines = ["תשלומים חוזרים:"]
    lines += [
        f"- {r['merchant']} ({label(r['category'])}): {format_ils(r['monthly_amount'])} "
        f"בחודש, ב-{r['months']} חודשים"
        for r in summary.get("recurring", [])
    ] or ["- אין"]
    lines.append("חריגות:")
    for a in summary.get("anomalies", []):
        if a["kind"] == "large_transaction":
            lines.append(f"- הוצאה גדולה: {a['merchant']} {format_ils(a['amount'])} ({a['date']})")
        else:
            lines.append(
                f"- {label(a['category'])} ב-{a['month']}: {format_ils(a['amount'])} "
                f"לעומת ממוצע {format_ils(a['average'])}"
            )
    if not summary.get("anomalies"):
        lines.append("- אין")
    return "\n".join(lines)


def execute_tool(name: str, args: dict[str, Any], state: dict[str, Any]) -> str:
    """Run one chat tool against the transactions and summary in the graph state."""
    if name == "search_budget_tips":
        return search_tips(str((args or {}).get("query", "")))
    transactions = [Transaction.from_state(t) for t in state.get("transactions") or []]
    summary = state.get("summary") or {}
    if not transactions:
        return "No transactions file is loaded."
    a = {k: str(v) if v is not None else "" for k, v in (args or {}).items()}
    if name == "get_category_total":
        return _total(transactions, a.get("category", ""), a.get("month", ""))
    if name == "list_transactions":
        return _list(transactions, a.get("category", ""), a.get("month", ""), a.get("text", ""))
    if name == "get_monthly_overview":
        return _overview(summary, a.get("month", ""))
    if name == "get_recurring_and_anomalies":
        return _recurring(summary)
    return f"Unknown tool: {name}"


def today_month() -> str:
    return date.today().strftime("%Y-%m")
