from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent import cli
from tests.conftest import ROOT, SAMPLE


def test_help_and_version() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "agent.cli", "--version"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert "1.0.0" in out.stdout


def test_missing_key_is_a_clear_error(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH", "")]))
    out = subprocess.run(
        [sys.executable, "-m", "agent.cli"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        input="",
        env=env,
    )
    assert out.returncode == 1
    assert "[ERROR] OPENROUTER_API_KEY" in out.stderr
    assert "Traceback" not in out.stderr


def test_analyze_command() -> None:
    message, error = cli.normalise_analyze_command(f"analyze {SAMPLE}")
    assert error is None and str(SAMPLE) in message
    _, missing = cli.normalise_analyze_command("analyze nope.csv")
    assert missing and "לא נמצא" in missing
    _, empty = cli.normalise_analyze_command("analyze")
    assert empty


def test_describe_error() -> None:
    class Fake(Exception):
        status_code = 402

    assert "402" in cli.describe_error(Fake("x"))
    assert "OPENROUTER_API_KEY" in cli.describe_error(KeyError("OPENROUTER_API_KEY"))


def test_interactive_session_with_fake_llm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.fake_llm import FakeLLM, install

    install(monkeypatch, FakeLLM(route="refuse"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    answers = iter(["help", f"analyze {SAMPLE}", "y", "מה בירת אוסטרליה?", "usage", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "[INFO] Entering Node: guardrail" in out
    assert "[INFO] Entering Node: approve_save" in out
    assert "[APPROVAL] save_budget_report -> reports/budget_report_2026-11.md" in out
    assert "הדוח נשמר: reports/budget_report_2026-11.md" in out
    assert "מצטער" in out
    assert (tmp_path / "reports" / "budget_report_2026-11.md").is_file()
