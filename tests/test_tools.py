from __future__ import annotations

from pathlib import Path

import pytest

from agent.tools import extract_csv_path, safe_report_name, save_report_file


def test_extract_paths(tmp_path: Path) -> None:
    folder = tmp_path / "My Files"
    folder.mkdir()
    (folder / "bank nov.csv").write_text("x", encoding="utf-8")
    assert extract_csv_path('נתח את "C:\\Users\\me\\bank.csv"') == "C:\\Users\\me\\bank.csv"
    assert extract_csv_path("תנתח לי את הקובץ C:\\Users\\me\\Downloads\\bank_november.csv") == (
        "C:\\Users\\me\\Downloads\\bank_november.csv"
    )
    spaced = f"תנתח לי את {folder}/bank nov.csv בבקשה"
    assert extract_csv_path(spaced) == f"{folder}/bank nov.csv"
    assert extract_csv_path("כמה הוצאנו על מזון?") is None


def test_safe_report_name() -> None:
    assert safe_report_name("../../etc/passwd", "2026-11") == "passwd.md"
    assert safe_report_name("", "2026-11") == "budget_report_2026-11.md"
    assert safe_report_name("דוח נובמבר", "2026-11") == "דוח נובמבר.md"


def test_save_inside_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = save_report_file("# x", "/tmp/elsewhere.md", "2026-11")
    assert path == Path("reports/elsewhere.md")
    assert (tmp_path / "reports" / "elsewhere.md").read_text(encoding="utf-8") == "# x"
