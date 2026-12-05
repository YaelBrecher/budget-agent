from __future__ import annotations

import pytest

from agent.categories import Category, categorize_by_rules, label, parse_category


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("שופרסל דיל", Category.GROCERIES),
        ("סופר-פארם", Category.HEALTH),  # longer keyword wins over "סופר"
        ("סופרגז", Category.UTILITIES),
        ("פז תחנת דלק", Category.TRANSPORT),
        ("חברת החשמל לישראל", Category.UTILITIES),
        ("תלמוד תורה בית יוסף", Category.EDUCATION),
        ("ועד הרבנים תרומה", Category.DONATIONS),
        ("עמלת ניהול חשבון", Category.FEES),
        ("RAMI LEVY", Category.GROCERIES),
    ],
)
def test_rules(description: str, expected: Category) -> None:
    assert categorize_by_rules(description) == expected


def test_income_rules_win_for_money_in() -> None:
    assert categorize_by_rules("ביטוח לאומי קצבת ילדים", amount_is_income=True) == Category.INCOME
    assert categorize_by_rules("ביטוח רכב הראל") == Category.INSURANCE
    assert categorize_by_rules("העברה לא מוכרת", amount_is_income=True) == Category.INCOME


def test_unknown_returns_none() -> None:
    assert categorize_by_rules('אורנים בע"מ') is None
    assert categorize_by_rules("גזרים טריים") is None  # "גז " must be a whole word


def test_parse_category_and_label() -> None:
    assert parse_category(" Groceries ") == Category.GROCERIES
    assert parse_category("מזון וסופר") == Category.GROCERIES
    assert parse_category("crypto") == Category.OTHER
    assert label("nope") == "אחר"
