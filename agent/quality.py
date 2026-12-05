"""Evaluator checks for the model-written part of the report (pure Python, no LLM).

The ``evaluate_report`` node uses these to decide: accept, send back to ``draft_report`` with
feedback, or (after the retry) fall back to the code-built tables only. This guarantees that
a saved report never contains an amount that was not computed by code.
"""

from __future__ import annotations

import json
import re
from typing import Any

OVERVIEW_HEADING = "### תמונת מצב"
TIPS_HEADING = "### המלצות"
MIN_TIPS = 3
MAX_TIPS = 5
# Money-looking numbers: 1,234 / 1,234.50 / 123.45 (years and plain counts are ignored).
_AMOUNT = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d{2}")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S", re.MULTILINE)


def _normalise(amount: str) -> str:
    value = amount.replace(",", "")
    return value[:-3] if value.endswith(".00") else value


def allowed_amounts(facts: dict[str, Any]) -> set[str]:
    """Every amount that appears in the facts the model received."""
    return {_normalise(a) for a in _AMOUNT.findall(json.dumps(facts, ensure_ascii=False))}


def check_narrative(narrative: str, facts: dict[str, Any]) -> list[str]:
    """Problems found in the overview + recommendations (empty list = accepted)."""
    problems: list[str] = []
    text = narrative or ""
    if OVERVIEW_HEADING not in text:
        problems.append(f'Missing the heading "{OVERVIEW_HEADING}".')
    if TIPS_HEADING not in text:
        problems.append(f'Missing the heading "{TIPS_HEADING}".')
    else:
        tips = len(_BULLET.findall(text.split(TIPS_HEADING, 1)[1]))
        if not MIN_TIPS <= tips <= MAX_TIPS:
            problems.append(
                f"Write {MIN_TIPS} to {MAX_TIPS} recommendations as a bulleted list (found {tips})."
            )
    allowed = allowed_amounts(facts)
    invented = sorted({a for a in _AMOUNT.findall(text) if _normalise(a) not in allowed})
    if invented:
        problems.append(
            "These amounts are not in the facts; copy amounts exactly from the JSON or omit them: "
            + ", ".join(invented)
        )
    return problems
