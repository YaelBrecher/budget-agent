"""Statements from different banks: the parser must not depend on one column layout."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest

from agent.budget import BudgetError
from agent.statement import classify_header, parse_csv_text, read_transactions
from tests.conftest import FIXTURES


def _amounts(text: str, resolver: Any = None) -> list[Decimal]:
    return [t.amount for t in parse_csv_text(text, resolver)]


@pytest.mark.parametrize(
    ("header", "field"),
    [
        ("תאריך ערך", "date"),
        ("Posting Date", "date"),
        ('סכום חיוב בש"ח', "amount"),
        ("בחובה", "debit"),
        ("Paid out", "debit"),
        ("זכות", "credit"),
        ('יתרה בש"ח', "balance"),
        ("שם בית העסק", "description"),
        ("Payee", "description"),
        ("אסמכתא", None),
    ],
)
def test_header_meaning(header: str, field: str | None) -> None:
    assert classify_header(header) == field


def test_balance_column_is_ignored() -> None:
    text = (
        'תאריך,תאריך ערך,תיאור,אסמכתא,בחובה,בזכות,יתרה בש"ח\n'
        '01/11/2026,01/11/2026,משכורת,1234,,"9,000.00","9,500.00"\n'
        '02/11/2026,02/11/2026,שופרסל,5678,450.10,,"9,049.90"\n'
    )
    transactions = parse_csv_text(text)
    assert [t.amount for t in transactions] == [Decimal("9000.00"), Decimal("-450.10")]
    assert transactions[1].description == "שופרסל"  # not the reference number


def test_card_prefers_charge_amount_over_original_currency() -> None:
    text = (
        "תאריך רכישה,שם בית העסק,סכום עסקה,מטבע מקור,סכום חיוב\n"
        "03/11/2026,AMAZON,20.00,USD,74.10\n"
        "04/11/2026,רמי לוי,310.00,ILS,310.00\n"
    )
    assert _amounts(text) == [Decimal("-74.10"), Decimal("-310.00")]


def test_no_header_is_inferred_from_content() -> None:
    text = "05/11/2026;Coffee shop;-18.50\n06/11/2026;Salary;8000\n07/11/2026;Gas;-250\n"
    assert _amounts(text) == [Decimal("-18.50"), Decimal("8000.00"), Decimal("-250.00")]


def test_ambiguous_layout_uses_the_model_and_validates_its_answer() -> None:
    text = "01/11/2026,שכר,,7000\n02/11/2026,מכולת,120,\n03/11/2026,דלק,300,\n"
    with pytest.raises(BudgetError):
        parse_csv_text(text)  # two money columns, no header, no model
    good = {"header_row": None, "date": 0, "description": 1, "debit": 2, "credit": 3}
    assert _amounts(text, lambda rows: good) == [
        Decimal("7000.00"),
        Decimal("-120.00"),
        Decimal("-300.00"),
    ]
    with pytest.raises(BudgetError):  # a mapping that points at a non-date column is rejected
        parse_csv_text(text, lambda rows: {"date": 1, "description": 0, "amount": 2})


def test_details_line_is_attached() -> None:
    text = "תאריך,תיאור,סכום\n01/11/2026,בנק הפועלים,1800\n,העברה מאת: 12-655-000529822 שכר דירה,\n"
    [transaction] = parse_csv_text(text)
    assert transaction.details == "העברה מאת: שכר דירה"
    assert "שכר דירה" in transaction.text


def test_pdf_statement_by_column_position() -> None:
    transactions = read_transactions(FIXTURES / "statement_english.pdf")
    assert [(t.description, t.amount) for t in transactions] == [
        ("Salary ACME", Decimal("12000.00")),
        ("Supermarket", Decimal("-512.40")),
        ("Electric company", Decimal("-300.00")),
        ("Refund shop", Decimal("50.00")),
    ]
    assert "groceries" in transactions[1].details


def test_unsupported_file(tmp_path: Any) -> None:
    other = tmp_path / "x.xlsx"
    other.write_bytes(b"x")
    with pytest.raises(BudgetError) as error:
        read_transactions(other)
    assert error.value.code == "not_supported"


def test_pdf_path_in_message() -> None:
    from agent.tools import extract_csv_path

    assert extract_csv_path('נתח את "C:\\Users\\me\\תנועות.pdf"') == "C:\\Users\\me\\תנועות.pdf"
