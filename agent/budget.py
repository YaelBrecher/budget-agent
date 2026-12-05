"""Pure budget logic: transactions, amount/date parsing and summary math. No LangChain here.
Reading files (CSV and PDF, any column layout) lives in agent/statement.py.

Amounts are handled as ``Decimal``. Inside the graph state they are stored as strings
(transactions) or rounded floats (summary) so that every value is JSON-serialisable.
Sign convention: a negative amount is money going out (expense), positive is money coming in.
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent.categories import Category

if TYPE_CHECKING:
    from agent.statement import ColumnResolver

MAX_ROWS = 5000
MAX_FILE_BYTES = 5 * 1024 * 1024
ENCODINGS = ("utf-8-sig", "cp1255")

DATE_FORMATS = ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d", "%d.%m.%Y", "%d.%m.%y", "%d-%m-%Y", "%Y/%m/%d")
CENT = Decimal("0.01")


class BudgetError(Exception):
    """A problem with the user's file. ``code`` maps to a Hebrew message in messages.py."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class Transaction:
    """One normalised transaction."""

    date: str  # ISO yyyy-mm-dd
    description: str
    amount: Decimal  # negative = expense
    category: str = ""
    details: str = ""  # extra line under the transaction (e.g. "העברה מאת: ... משכורת")

    @property
    def month(self) -> str:
        return self.date[:7]

    def to_state(self) -> dict[str, str]:
        data = asdict(self)
        data["amount"] = str(self.amount)
        return data

    @classmethod
    def from_state(cls, data: dict[str, Any]) -> Transaction:
        return cls(
            date=str(data["date"]),
            description=str(data["description"]),
            amount=Decimal(str(data["amount"])),
            category=str(data.get("category", "")),
            details=str(data.get("details", "")),
        )

    @property
    def text(self) -> str:
        """Description plus details: what rules and the model see when categorising."""
        return f"{self.description} – {self.details}" if self.details else self.description


# -- parsing -------------------------------------------------------------------------------


def parse_amount(value: str) -> Decimal | None:
    """Parse '1,234.50', '-1,234.50', '(1,234.50)', '1234.50-', '₪ 12' into a Decimal."""
    text = (value or "").strip()
    if not text:
        return None
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative, text = True, text[1:-1]
    text = re.sub(r"[₪$€\s‎‏]|ש\"ח|שח|ils|nis", "", text, flags=re.IGNORECASE)
    if text.endswith("-"):
        negative, text = True, text[:-1]
    if text.startswith("-"):
        negative, text = not negative, text[1:]
    text = text.replace(",", "")
    if not text:
        return None
    try:
        amount = Decimal(text)
    except InvalidOperation:
        return None
    return -amount if negative else amount


def parse_date(value: str) -> date | None:
    """Parse the date formats seen in Israeli bank and card exports."""
    text = (value or "").strip().split(" ")[0]
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def decode_bytes(raw: bytes) -> str:
    """Decode with UTF-8 (with or without BOM), then cp1255 (common in Israeli bank exports)."""
    for encoding in ENCODINGS:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise BudgetError("bad_encoding")


def parse_csv_text(text: str, resolver: ColumnResolver | None = None) -> list[Transaction]:
    """Parse the text of a bank/credit-card CSV (see agent/statement.py)."""
    from agent.statement import parse_csv_text as parse

    return parse(text, resolver)


def read_transactions(
    path: str | Path, resolver: ColumnResolver | None = None
) -> list[Transaction]:
    """Read a CSV or PDF statement from disk (see agent/statement.py)."""
    from agent.statement import read_transactions as read

    return read(path, resolver)


# -- summary -------------------------------------------------------------------------------


def _money(value: Decimal) -> float:
    return float(value.quantize(CENT, rounding=ROUND_HALF_UP))


def _merchant_key(description: str) -> str:
    """Normalise a description for grouping: drop digits, punctuation and extra spaces."""
    text = re.sub(r"[\d#*/\\.,:;\-_()]+", " ", description.lower())
    return re.sub(r"\s+", " ", text).strip()


def compute_summary(transactions: list[Transaction]) -> dict[str, Any]:
    """Monthly and category totals, top merchants, recurring payments and anomalies."""
    if not transactions:
        raise BudgetError("no_rows")
    months = sorted({t.month for t in transactions})
    income: dict[str, Decimal] = defaultdict(Decimal)
    expenses: dict[str, Decimal] = defaultdict(Decimal)
    by_month_category: dict[str, dict[str, Decimal]] = {m: defaultdict(Decimal) for m in months}
    by_category: dict[str, Decimal] = defaultdict(Decimal)
    merchants: dict[str, Decimal] = defaultdict(Decimal)
    merchant_names: dict[str, str] = {}

    for t in transactions:
        category = t.category or Category.OTHER.value
        if category == Category.INCOME.value:
            income[t.month] += t.amount
            continue
        spent = -t.amount  # refunds (positive) reduce the category's spending
        expenses[t.month] += spent
        by_month_category[t.month][category] += spent
        by_category[category] += spent
        key = _merchant_key(t.description) or t.description
        merchants[key] += spent
        merchant_names.setdefault(key, t.description)

    monthly = [
        {
            "month": m,
            "income": _money(income[m]),
            "expenses": _money(expenses[m]),
            "net": _money(income[m] - expenses[m]),
            "by_category": {
                c: _money(v)
                for c, v in sorted(by_month_category[m].items(), key=lambda kv: -kv[1])
                if v != 0
            },
        }
        for m in months
    ]
    top_merchants = [
        {"merchant": merchant_names[k], "total": _money(v)}
        for k, v in sorted(merchants.items(), key=lambda kv: -kv[1])[:5]
        if v > 0
    ]

    total_income = sum(income.values(), Decimal(0))
    total_expenses = sum(expenses.values(), Decimal(0))
    report_month = months[-1]
    previous_month = months[-2] if len(months) > 1 else None
    return {
        "months": months,
        "report_month": report_month,
        "previous_month": previous_month,
        "transaction_count": len(transactions),
        "total_income": _money(total_income),
        "total_expenses": _money(total_expenses),
        "net": _money(total_income - total_expenses),
        "average_monthly_expenses": _money(total_expenses / len(months)),
        "by_category": {
            c: _money(v) for c, v in sorted(by_category.items(), key=lambda kv: -kv[1]) if v != 0
        },
        "monthly": monthly,
        "top_merchants": top_merchants,
        "recurring": find_recurring(transactions),
        "anomalies": find_anomalies(transactions, monthly),
        "category_changes": category_changes(monthly),
    }


def find_recurring(transactions: list[Transaction]) -> list[dict[str, Any]]:
    """Expenses that repeat with a similar amount (within 5%) in at least two months."""
    groups: dict[str, list[Transaction]] = defaultdict(list)
    for t in transactions:
        if t.amount < 0 and t.category != Category.INCOME.value:
            groups[_merchant_key(t.description)].append(t)
    recurring: list[dict[str, Any]] = []
    for items in groups.values():
        months = {t.month for t in items}
        if len(months) < 2:
            continue
        amounts = [-t.amount for t in items]
        median = Decimal(str(statistics.median(amounts)))
        if median == 0 or any(abs(a - median) > median * Decimal("0.05") for a in amounts):
            continue
        recurring.append(
            {
                "merchant": items[0].description,
                "category": items[0].category or Category.OTHER.value,
                "monthly_amount": _money(median),
                "months": len(months),
            }
        )
    recurring.sort(key=lambda r: -float(r["monthly_amount"]))
    return recurring[:10]


def find_anomalies(
    transactions: list[Transaction], monthly: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Unusually large single expenses, and categories well above their monthly average."""
    anomalies: list[dict[str, Any]] = []
    # Fixed payments (mortgage, tuition) are large but expected: not an anomaly.
    recurring = {_merchant_key(r["merchant"]) for r in find_recurring(transactions)}
    spent = [
        -t.amount
        for t in transactions
        if t.amount < 0 and _merchant_key(t.description) not in recurring
    ]
    if len(spent) >= 5:
        mean = statistics.fmean(float(a) for a in spent)
        stdev = statistics.pstdev(float(a) for a in spent)
        threshold = mean + 2 * stdev
        large = sorted(
            (
                t
                for t in transactions
                if t.amount < 0
                and float(-t.amount) > threshold
                and _merchant_key(t.description) not in recurring
            ),
            key=lambda t: t.amount,
        )[:5]
        anomalies.extend(
            {
                "kind": "large_transaction",
                "date": t.date,
                "merchant": t.description,
                "category": t.category or Category.OTHER.value,
                "amount": _money(-t.amount),
            }
            for t in large
        )
    if len(monthly) >= 2:
        last = monthly[-1]
        earlier = monthly[:-1]
        for category, amount in last["by_category"].items():
            average = statistics.fmean(m["by_category"].get(category, 0.0) for m in earlier)
            if average > 0 and amount > average * 1.3 and amount - average >= 100:
                anomalies.append(
                    {
                        "kind": "category_above_average",
                        "month": last["month"],
                        "category": category,
                        "amount": amount,
                        "average": round(average, 2),
                    }
                )
    return anomalies


def category_changes(monthly: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Change per category between the last two months, largest increase first."""
    if len(monthly) < 2:
        return []
    previous, last = monthly[-2]["by_category"], monthly[-1]["by_category"]
    changes = [
        {
            "category": c,
            "previous": previous.get(c, 0.0),
            "current": last.get(c, 0.0),
            "change": round(last.get(c, 0.0) - previous.get(c, 0.0), 2),
        }
        for c in sorted(set(previous) | set(last))
    ]
    changes.sort(key=lambda c: -float(c["change"]))
    return changes


def format_ils(amount: float | Decimal) -> str:
    """Display format for money: 1,234.50 ₪."""
    return f"{Decimal(str(amount)):,.2f} ₪"


def filter_transactions(
    transactions: list[Transaction],
    category: str | None = None,
    month: str | None = None,
    text: str | None = None,
) -> list[Transaction]:
    """Filter by category id, month (YYYY-MM) and free text in the description."""
    result = transactions
    if category:
        result = [t for t in result if t.category == category]
    if month:
        result = [t for t in result if t.month == month]
    if text:
        needle = text.strip().lower()
        result = [t for t in result if needle in t.description.lower()]
    return result
