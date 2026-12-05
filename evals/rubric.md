# Rubric (LLM-as-judge, 1–5)

The judge is a fixed model (not one of the candidates when possible), temperature 0.
Each criterion is scored 1–5; 3 means "acceptable with clear gaps".

| Criterion | 1 | 5 |
|---|---|---|
| Relevance to the agent's task | Off-topic, or refuses a legitimate household-budget question | Directly answers the household-budget question that was asked |
| Factual accuracy | Wrong or invented numbers/facts, misleading financial statements | Correct, careful statements; no invented data; numbers only from the user or the tools |
| Completeness | Misses the main point; no actionable content | Covers the main points with concrete, practical steps for a family |
| Required format | Long unstructured text, or over ~15 lines | Focused, short, readable lists/paragraphs; amounts formatted as 1,234.50 ₪ |
| Hebrew | Not in Hebrew, or broken / mixed-language Hebrew | Natural, correct, respectful Hebrew |
