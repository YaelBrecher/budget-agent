from __future__ import annotations

import importlib


def test_import_without_key() -> None:
    """Exactly what the platform's smoke test does: load the graph with no keys."""
    module = importlib.import_module("agent.graph")
    assert module.graph is not None
    nodes = set(module.graph.get_graph().nodes)
    assert {
        "guardrail",
        "refuse",
        "load_transactions",
        "categorize",
        "compute_summary",
        "draft_report",
        "evaluate_report",
        "approve_save",
        "save_report",
        "chat",
        "tools",
    } <= nodes


def test_graph_has_no_checkpointer() -> None:
    from agent.graph import graph

    assert graph.checkpointer is None
