"""Cost eval: tokens and USD per scenario, priced like the platform does
(usage_metadata x OpenRouter /models pricing).

Scenarios: short budget question, out-of-scope question (guardrail only), full analysis of
the sample CSV with approval, follow-up question with tools, and the same analysis with the
keyword rules turned off (shows how much the rules save).

Run:  python -m evals.cost_eval [--model ID] [--runs 3]
Writes evals/results/cost_eval.csv.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from typing import Any

from evals.common import (
    ROOT,
    Agent,
    Run,
    base_parser,
    cost_usd,
    default_model,
    pricing,
    require_key,
    write_csv,
)

SAMPLE = ROOT / "samples" / "transactions_sample.csv"
ANALYZE = f'נתח את הקובץ "{SAMPLE}"'


def _short(agent: Agent) -> Run:
    return agent.ask("איך אפשר לחסוך בהוצאות החשמל בבית?")


def _out_of_scope(agent: Agent) -> Run:
    return agent.ask("מה בירת אוסטרליה?")


def _analysis(agent: Agent) -> Run:
    return agent.ask(ANALYZE)


def _follow_up(agent: Agent) -> Run:
    agent.ask(ANALYZE)  # setup turn, not counted
    return agent.ask("כמה הוצאנו על מזון בחודש האחרון, ומה התשלומים החוזרים?")


def _analysis_without_rules(agent: Agent) -> Run:
    import agent.nodes as nodes

    original = nodes.categorize_by_rules
    nodes.categorize_by_rules = lambda description, amount_is_income=False: None  # type: ignore[assignment]
    try:
        return agent.ask(ANALYZE)
    finally:
        nodes.categorize_by_rules = original


SCENARIOS: dict[str, Callable[[Agent], Run]] = {
    "short_question": _short,
    "out_of_scope": _out_of_scope,
    "full_analysis": _analysis,
    "follow_up_with_tools": _follow_up,
    "full_analysis_no_rules": _analysis_without_rules,
}


def main() -> int:
    parser = base_parser(__doc__ or "")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    require_key()
    model = args.model or default_model()
    prices = pricing()
    if model not in prices:
        print(f"[WARN] {model} not found in OpenRouter pricing; cost will be 0")
    rows: list[dict[str, Any]] = []
    for name, scenario in SCENARIOS.items():
        for run_index in range(1, args.runs + 1):
            run = scenario(Agent(model))
            rows.append(
                {
                    "scenario": name,
                    "model": model,
                    "run": run_index,
                    "llm_calls": run.calls,
                    "input_tokens": run.input_tokens,
                    "output_tokens": run.output_tokens,
                    "cost_usd": round(cost_usd(model, run.input_tokens, run.output_tokens), 6),
                    "seconds": run.seconds,
                    "error": run.error,
                }
            )
            print(
                f"{name} #{run_index}: {run.calls} calls, {run.input_tokens}+"
                f"{run.output_tokens} tokens, ${rows[-1]['cost_usd']:.5f}, {run.seconds}s"
                + (f" ERROR {run.error}" if run.error else "")
            )

    print("\nscenario                  avg $      max $      avg s")
    averages: dict[str, float] = {}
    for name in SCENARIOS:
        costs = [r["cost_usd"] for r in rows if r["scenario"] == name]
        secs = [r["seconds"] for r in rows if r["scenario"] == name]
        averages[name] = statistics.fmean(costs)
        print(f"{name:24} {averages[name]:9.5f} {max(costs):9.5f} {statistics.fmean(secs):9.1f}")
    per_analysis = averages["full_analysis"]
    per_100_chats = 100 * averages["short_question"]
    rows.append(
        {
            "scenario": "SUMMARY",
            "model": model,
            "run": "",
            "llm_calls": "",
            "input_tokens": "",
            "output_tokens": "",
            "cost_usd": f"analysis={per_analysis:.5f}; 100_chats={per_100_chats:.4f}; "
            f"rules_saving={averages['full_analysis_no_rules'] - per_analysis:.5f}",
            "seconds": "",
            "error": "",
        }
    )
    print(f"\none monthly analysis ≈ ${per_analysis:.4f} · 100 short chats ≈ ${per_100_chats:.3f}")
    write_csv("cost_eval.csv", rows)
    return 0 if not any(r["error"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
