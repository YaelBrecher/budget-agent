"""Token usage and cost, shown after every task in the CLI and the desktop app.

Prices are USD per token from OpenRouter's public /models list (one request per process, short
timeout). Offline, a small table of the supported models is used instead. Free models (":free")
cost 0 in practice; their theoretical cost uses the paid variant of the same model.
"""

from __future__ import annotations

import json
import threading
import urllib.request
from dataclasses import dataclass
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

MODELS_URL = "https://openrouter.ai/api/v1/models"
FETCH_TIMEOUT_S = 5

# USD per 1M tokens (prompt, completion), OpenRouter list prices, December 2026.
FALLBACK_PER_MILLION: dict[str, tuple[float, float]] = {
    "google/gemini-2.5-flash-lite": (0.10, 0.40),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "meta-llama/llama-3.3-70b-instruct": (0.59, 0.79),
    "mistralai/mistral-small-3.2-24b-instruct": (0.075, 0.20),
}

_lock = threading.Lock()
_live: dict[str, tuple[float, float]] | None = None


def _fetch_live() -> dict[str, tuple[float, float]]:
    with urllib.request.urlopen(MODELS_URL, timeout=FETCH_TIMEOUT_S) as response:
        payload = json.loads(response.read().decode("utf-8"))
    prices: dict[str, tuple[float, float]] = {}
    for model in payload.get("data", []):
        p = model.get("pricing") or {}
        try:
            prices[str(model["id"])] = (float(p.get("prompt", 0)), float(p.get("completion", 0)))
        except (KeyError, TypeError, ValueError):
            continue
    return prices


def price_table(online: bool = True) -> dict[str, tuple[float, float]]:
    """USD per token for every known model (live list when reachable, else the fallback)."""
    global _live
    with _lock:
        if _live is None and online:
            try:
                _live = _fetch_live()
            except Exception:  # offline or blocked: fall back silently
                _live = {}
        table = {k: (p / 1e6, c / 1e6) for k, (p, c) in FALLBACK_PER_MILLION.items()}
        table.update(_live or {})
        return table


def model_prices(model: str, online: bool = True) -> tuple[tuple[float, float], bool]:
    """((prompt, completion) USD per token, is_free). Free models get the paid variant's price."""
    table = price_table(online)
    free = model.endswith(":free")
    base = model.removesuffix(":free")
    if base in table:
        return table[base], free
    # Providers sometimes answer with a dated variant (e.g. "...-001"): longest prefix match.
    matches = [k for k in table if base.startswith(k)]
    return (table[max(matches, key=len)] if matches else (0.0, 0.0)), free


@dataclass
class ModelUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class UsageTracker(BaseCallbackHandler):
    """LangChain callback: counts every LLM call (internal routing/categorising calls too)."""

    def __init__(self, fallback_model: str = "unknown") -> None:
        super().__init__()
        self.fallback_model = fallback_model  # used when the reply does not name its model
        self.by_model: dict[str, ModelUsage] = {}
        self._lock = threading.Lock()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None) or {}
                meta = getattr(message, "response_metadata", None) or {}
                model = str(meta.get("model_name") or meta.get("model") or self.fallback_model)
                with self._lock:
                    entry = self.by_model.setdefault(model, ModelUsage())
                    entry.calls += 1
                    entry.input_tokens += int(usage.get("input_tokens", 0))
                    entry.output_tokens += int(usage.get("output_tokens", 0))

    def add(self, other: UsageTracker) -> None:
        for model, u in other.by_model.items():
            entry = self.by_model.setdefault(model, ModelUsage())
            entry.calls += u.calls
            entry.input_tokens += u.input_tokens
            entry.output_tokens += u.output_tokens

    def totals(self, online: bool = True) -> dict[str, Any]:
        """Calls, tokens, actual cost and theoretical cost (free models priced as paid)."""
        calls = inp = out = 0
        actual = theoretical = 0.0
        for model, u in self.by_model.items():
            (prompt, completion), free = model_prices(model, online)
            cost = u.input_tokens * prompt + u.output_tokens * completion
            calls += u.calls
            inp += u.input_tokens
            out += u.output_tokens
            theoretical += cost
            actual += 0.0 if free else cost
        return {
            "calls": calls,
            "input_tokens": inp,
            "output_tokens": out,
            "cost_usd": round(actual, 6),
            "theoretical_cost_usd": round(theoretical, 6),
        }


def format_cost(totals: dict[str, Any]) -> str:
    """One line for the terminal: calls, tokens and cost."""
    text = (
        f"{totals['calls']} LLM calls · tokens in/out "
        f"{totals['input_tokens']:,}/{totals['output_tokens']:,} · ${totals['cost_usd']:.5f}"
    )
    if totals["theoretical_cost_usd"] > totals["cost_usd"]:
        text += f" (theoretical ${totals['theoretical_cost_usd']:.5f})"
    return text
