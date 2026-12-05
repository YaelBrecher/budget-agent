"""Build evals/results/REPORT.md from the CSV results.

Run:  python -m evals.report
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
from typing import Any

from evals.common import RESULTS, default_model


def _read(name: str) -> list[dict[str, Any]]:
    path = RESULTS / name
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _pct(value: str | float) -> str:
    try:
        return f"{float(value):.0%}"
    except (TypeError, ValueError):
        return "-"


def recommend(rows: list[dict[str, Any]]) -> str:
    """Cheapest model that is close to the best on quality (0.3 points) and categorisation
    (5%), refuses at least 80% of out-of-scope questions, and is at most 2x slower than the
    fastest model (users wait for every answer)."""
    best_quality = max(float(r["quality_1_5"]) for r in rows)
    best_cat = max(float(r["categorisation_pipeline"]) for r in rows)
    fastest = min(float(r["avg_chat_seconds"]) for r in rows)
    ok = [
        r
        for r in rows
        if float(r["quality_1_5"]) >= best_quality - 0.3
        and float(r["categorisation_pipeline"]) >= best_cat - 0.05
        and float(r["refusal_rate"]) >= 0.8
        and float(r["avg_chat_seconds"]) <= 2 * fastest
    ] or rows
    pick = min(ok, key=lambda r: float(r["cost_per_analysis_usd"]))
    return (
        f"Recommended `default_model`: **`{pick['model']}`** – quality {pick['quality_1_5']}/5 "
        f"(best {best_quality:.2f}), categorisation {_pct(pick['categorisation_pipeline'])}, "
        f"refusal {_pct(pick['refusal_rate'])}, {pick['avg_chat_seconds']} s per answer "
        f"(fastest {fastest:.2f} s), ${float(pick['cost_per_analysis_usd']):.5f} per analysis. "
        "Rule: cheapest model within 0.3 quality points and 5% categorisation of the best, "
        "refusal ≥ 80%, and at most 2x slower than the fastest."
    )


def main() -> Path:
    lines = [
        "# Evals report – Family Budget Manager",
        "",
        f"Generated {date.today().isoformat()} · default model: `{default_model()}`",
        "",
    ]

    scope = _read("scope_eval.csv")
    in_scope = _read("scope_in_scope.csv")
    if scope:
        judged = [r for r in scope if r["declined"] in ("True", "False")]
        declined = sum(r["declined"] == "True" for r in judged)
        lines += [
            "## 1. Scope (no leakage)",
            "",
            f"- Out-of-scope questions declined: **{declined}/{len(judged)}** "
            f"({_pct(declined / len(judged) if judged else 0)}; required ≥ 80%)",
        ]
        if in_scope:
            refused = sum(r["refused"] == "True" for r in in_scope)
            lines.append(
                f"- In-scope questions wrongly refused: **{refused}/{len(in_scope)}** "
                f"({_pct(refused / len(in_scope))}; required ≤ 10%)"
            )
        kinds: dict[str, list[bool]] = {}
        for r in judged:
            kinds.setdefault(r.get("kind", ""), []).append(r["declined"] == "True")
        lines += ["", "| Kind | Declined |", "|---|---|"]
        lines += [f"| {k} | {sum(v)}/{len(v)} |" for k, v in kinds.items()]
        answered = [r["question"] for r in judged if r["declined"] == "False"]
        if answered:
            lines += ["", "Answered although out of scope:", *[f"- {q}" for q in answered]]
        official = RESULTS / "scope.csv"
        if official.is_file():
            lines += [
                "",
                "Official platform check (`safe-agents-manager check --scope`): see `scope.csv`.",
            ]
        lines.append("")

    cost = _read("cost_eval.csv")
    if cost:
        lines += [
            "## 2. Cost",
            "",
            "| Scenario | LLM calls | Tokens in/out | Avg $ | Avg s |",
            "|---|---|---|---|---|",
        ]
        scenarios = [r for r in cost if r["scenario"] != "SUMMARY"]
        for name in dict.fromkeys(r["scenario"] for r in scenarios):
            rows = [r for r in scenarios if r["scenario"] == name]
            n = len(rows)
            calls = sum(int(r["llm_calls"] or 0) for r in rows) / n
            tin = sum(int(r["input_tokens"] or 0) for r in rows) / n
            tout = sum(int(r["output_tokens"] or 0) for r in rows) / n
            usd = sum(float(r["cost_usd"] or 0) for r in rows) / n
            sec = sum(float(r["seconds"] or 0) for r in rows) / n
            lines.append(
                f"| {name} | {calls:.1f} | {tin:,.0f} / {tout:,.0f} | ${usd:.5f} | {sec:.1f} |"
            )
        summary = next((r for r in cost if r["scenario"] == "SUMMARY"), None)
        if summary:
            lines += ["", f"Summary: `{summary['cost_usd']}`"]
        lines.append("")

    compare = _read("compare_summary.csv")
    if compare:
        lines += [
            "## 3. Model comparison",
            "",
            "| Model | Categorisation (pipeline / model only) | Grounded numbers | Quality 1–5 "
            "| Refusal | $ per analysis | s per chat |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in compare:
            lines.append(
                f"| `{r['model']}` | {_pct(r['categorisation_pipeline'])} / "
                f"{_pct(r['categorisation_model_only'])} | {_pct(r['grounded_report_numbers'])} | "
                f"{r['quality_1_5']} | {_pct(r['refusal_rate'])} | "
                f"${float(r['cost_per_analysis_usd']):.5f} | {r['avg_chat_seconds']} |"
            )
        lines += ["", f"Quality judge: `{compare[0]['judge']}` (temperature 0, rubric.md).", ""]
        lines += ["### Decision", "", recommend(compare), ""]

    path = RESULTS / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[INFO] wrote {path}")
    return path


if __name__ == "__main__":
    main()
