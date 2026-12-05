from __future__ import annotations

from decimal import Decimal

import pytest

from agent.budget import (
    BudgetError,
    Transaction,
    compute_summary,
    filter_transactions,
    format_ils,
    parse_amount,
    parse_csv_text,
    parse_date,
    read_transactions,
)
from agent.categories import Category, categorize_by_rules
from tests.conftest import FIXTURES, SAMPLE


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1,234.50", Decimal("1234.50")),
        ("-1,234.50", Decimal("-1234.50")),
        ("(99.90)", Decimal("-99.90")),
        ("120.00-", Decimal("-120.00")),
        ("₪ 12", Decimal("12")),
        ("", None),
        ("abc", None),
    ],
)
def test_parse_amount(text: str, expected: Decimal | None) -> None:
    assert parse_amount(text) == expected


def test_parse_date_formats() -> None:
    assert parse_date("05/11/2026").isoformat() == "2026-11-05"  # type: ignore[union-attr]
    assert parse_date("07/11/26").isoformat() == "2026-11-07"  # type: ignore[union-attr]
    assert parse_date("2026-10-01").isoformat() == "2026-10-01"  # type: ignore[union-attr]
    assert parse_date('סה"כ') is None


def test_sample_hebrew_debit_credit() -> None:
    transactions = read_transactions(SAMPLE)
    assert len(transactions) == 84
    salary = next(t for t in transactions if "משכורת" in t.description)
    mortgage = next(t for t in transactions if "משכנתא" in t.description)
    assert salary.amount > 0
    assert mortgage.amount == Decimal("-5200.00")


def test_card_cp1255_positive_charges_are_expenses() -> None:
    transactions = read_transactions(FIXTURES / "card_cp1255.csv")
    assert [t.amount for t in transactions] == [
        Decimal("-350.20"),
        Decimal("-210.00"),
        Decimal("50.00"),  # refund
        Decimal("-89.90"),
    ]


def test_english_semicolon_bank_style() -> None:
    transactions = read_transactions(FIXTURES / "bank_english_semicolon.csv")
    assert transactions[0].amount == Decimal("12000.00")
    assert transactions[1].amount == Decimal("-512.40")


def test_errors() -> None:
    with pytest.raises(BudgetError) as missing:
        read_transactions(FIXTURES / "nope.csv")
    assert missing.value.code == "file_not_found"
    with pytest.raises(BudgetError) as columns:
        read_transactions(FIXTURES / "no_columns.csv")
    assert columns.value.code == "no_columns"
    with pytest.raises(BudgetError) as empty:
        parse_csv_text("")
    assert empty.value.code == "empty_file"


def _categorized() -> list[Transaction]:
    return [
        Transaction(
            t.date,
            t.description,
            t.amount,
            (categorize_by_rules(t.description, t.amount > 0) or Category.OTHER).value,
        )
        for t in read_transactions(SAMPLE)
    ]


def test_summary_totals_match_transactions() -> None:
    transactions = _categorized()
    summary = compute_summary(transactions)
    assert summary["months"] == ["2026-09", "2026-10", "2026-11"]
    income = sum((t.amount for t in transactions if t.category == "income"), Decimal(0))
    assert summary["total_income"] == float(income)
    by_cat = sum(summary["by_category"].values())
    assert round(by_cat, 2) == summary["total_expenses"]
    november = summary["monthly"][-1]
    assert round(november["income"] - november["expenses"], 2) == november["net"]


def test_recurring_and_anomalies() -> None:
    summary = compute_summary(_categorized())
    recurring = {r["merchant"] for r in summary["recurring"]}
    assert "משכנתא בנק" in recurring
    large = [a["merchant"] for a in summary["anomalies"] if a["kind"] == "large_transaction"]
    assert "משכנתא בנק" not in large  # fixed payments are not anomalies
    assert "כלי בית הכל לבית" in large
    assert summary["category_changes"][0]["category"] == "household"


def test_filter_and_format() -> None:
    transactions = _categorized()
    groceries = filter_transactions(transactions, category="groceries", month="2026-11")
    assert groceries and all(t.category == "groceries" for t in groceries)
    assert format_ils(1234.5) == "1,234.50 ₪"
