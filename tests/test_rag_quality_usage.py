"""Pure-Python parts added for the evaluator, the RAG extension and the cost display."""

from __future__ import annotations

from agent.quality import check_narrative
from agent.rag import index, search_tips, tokenize
from agent.usage import ModelUsage, UsageTracker, format_cost, model_prices

FACTS = {"income": "17,180.00 ₪", "expenses": "12,345.50 ₪", "balance": "4,834.50 ₪"}
GOOD = (
    "### תמונת מצב\nההכנסות 17,180.00 ₪, ההוצאות 12,345.50 ₪ והיתרה 4,834.50 ₪ (2026).\n\n"
    "### המלצות\n- א\n- ב\n- ג"
)


def test_rag_finds_the_right_guide() -> None:
    assert index().search("איך לחסוך בחשמל?")[0][0].id == "electricity"
    assert index().search("כמה לשים בקרן חירום")[0][0].id == "emergency-fund"
    assert index().search("לבטל מנויים")[0][0].id == "subscriptions"
    assert "מקור:" in search_tips("חיסכון בקניות בסופר")


def test_hebrew_prefix_normalisation() -> None:
    assert "חשמל" in tokenize("בחשמל")


def test_evaluator_accepts_grounded_report() -> None:
    assert check_narrative(GOOD, FACTS) == []
    assert check_narrative(GOOD.replace("17,180.00", "17,180"), FACTS) == []


def test_evaluator_rejects_invented_amounts_and_bad_format() -> None:
    assert "4,900" in check_narrative(GOOD.replace("4,834.50", "4,900"), FACTS)[0]
    assert check_narrative("### תמונת מצב\nטקסט\n\n### המלצות\n- רק אחת", FACTS)
    assert check_narrative("בלי כותרות", FACTS)


def test_cost_uses_prices_and_theoretical_cost_for_free_models() -> None:
    (prompt, completion), free = model_prices("openai/gpt-4o-mini", online=False)
    assert prompt > 0 and completion > 0 and not free
    tracker = UsageTracker()
    tracker.by_model["openai/gpt-4o-mini"] = ModelUsage(2, 1_000_000, 0)
    tracker.by_model["openai/gpt-4o-mini:free"] = ModelUsage(1, 1_000_000, 0)
    totals = tracker.totals(online=False)
    assert totals["calls"] == 3
    assert totals["cost_usd"] == 0.15  # the free model costs nothing in practice
    assert totals["theoretical_cost_usd"] == 0.30  # ...but is priced like the paid one
    assert "theoretical" in format_cost(totals)


def test_dated_model_variant_gets_base_price() -> None:
    assert model_prices("google/gemini-2.5-flash-lite-001", online=False)[0][0] > 0
