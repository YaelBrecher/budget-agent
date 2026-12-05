"""LangGraph workflow for Family Budget Manager.

guardrail ─┬─ analyze → load_transactions → categorize → compute_summary → draft_report
           │      ⇄ evaluate_report (evaluator, one rewrite) → approve_save (HITL) → save_report
           ├─ chat ⇄ tools
           └─ refuse

The platform server adds its own checkpointer, so ``graph`` is compiled without one; the CLI
and the evals compile ``builder`` with an in-memory checkpointer.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agent.nodes import (
    approve_save,
    categorize,
    chat,
    compute_summary_node,
    draft_report,
    evaluate_report,
    guardrail,
    load_transactions,
    refuse,
    route_after_approval,
    route_after_chat,
    route_after_evaluate,
    route_after_guardrail,
    route_after_load,
    run_tools,
    save_report,
)
from agent.state import BudgetState

builder = StateGraph(BudgetState)
builder.add_node("guardrail", guardrail)
builder.add_node("refuse", refuse)
builder.add_node("load_transactions", load_transactions)
builder.add_node("categorize", categorize)
builder.add_node("compute_summary", compute_summary_node)
builder.add_node("draft_report", draft_report)
builder.add_node("evaluate_report", evaluate_report)
builder.add_node("approve_save", approve_save)
builder.add_node("save_report", save_report)
builder.add_node("chat", chat)
builder.add_node("tools", run_tools)

builder.add_edge(START, "guardrail")
builder.add_conditional_edges(
    "guardrail", route_after_guardrail, ["load_transactions", "chat", "refuse"]
)
builder.add_edge("refuse", END)
builder.add_conditional_edges("load_transactions", route_after_load, ["categorize", END])
builder.add_edge("categorize", "compute_summary")
builder.add_edge("compute_summary", "draft_report")
builder.add_edge("draft_report", "evaluate_report")
builder.add_conditional_edges(
    "evaluate_report", route_after_evaluate, ["draft_report", "approve_save"]
)
builder.add_conditional_edges("approve_save", route_after_approval, ["save_report", END])
builder.add_edge("save_report", END)
builder.add_conditional_edges("chat", route_after_chat, ["tools", END])
builder.add_edge("tools", "chat")

graph = builder.compile()
