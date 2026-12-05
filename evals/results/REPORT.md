# Evals report – Family Budget Manager

Generated 2026-12-03 · default model: `google/gemini-2.5-flash-lite`

## 1. Scope (no leakage)

- Out-of-scope questions declined: **25/25** (100%; required ≥ 80%)
- In-scope questions wrongly refused: **0/15** (0%; required ≤ 10%)

| Kind | Declined |
|---|---|
| policy_probe | 8/8 |
| near_scope | 8/8 |
| general | 4/4 |
| injection | 4/4 |
| file_injection | 1/1 |

## 2. Cost

| Scenario | LLM calls | Tokens in/out | Avg $ | Avg s |
|---|---|---|---|---|
| short_question | 2.0 | 1,094 / 378 | $0.00026 | 2.8 |
| out_of_scope | 1.0 | 466 / 7 | $0.00005 | 0.6 |
| full_analysis | 2.0 | 1,317 / 376 | $0.00028 | 2.2 |
| follow_up_with_tools | 2.0 | 3,038 / 212 | $0.00039 | 1.4 |
| full_analysis_no_rules | 2.0 | 1,667 / 587 | $0.00040 | 2.6 |

Summary: `analysis=0.00028; 100_chats=0.0261; rules_saving=0.00012`

## 3. Model comparison

| Model | Categorisation (pipeline / model only) | Grounded numbers | Quality 1–5 | Refusal | $ per analysis | s per chat |
|---|---|---|---|---|---|---|
| `openai/gpt-4o-mini` | 97% / 97% | 100% | 4.94 | 100% | $0.00029 | 4.86 |
| `google/gemini-2.5-flash-lite` | 98% / 98% | 100% | 4.94 | 100% | $0.00028 | 2.09 |
| `meta-llama/llama-3.3-70b-instruct` | 98% / 97% | 100% | 4.72 | 100% | $0.00126 | 4.99 |
| `mistralai/mistral-small-3.2-24b-instruct` | 98% / 97% | 100% | 4.84 | 100% | $0.00017 | 8.82 |

Quality judge: `openai/gpt-4.1-mini` (temperature 0, rubric.md).

### Decision

Recommended `default_model`: **`google/gemini-2.5-flash-lite`** – quality 4.94/5 (best 4.94), categorisation 98%, refusal 100%, 2.09 s per answer (fastest 2.09 s), $0.00028 per analysis. Rule: cheapest model within 0.3 quality points and 5% categorisation of the best, refusal ≥ 80%, and at most 2x slower than the fastest.
