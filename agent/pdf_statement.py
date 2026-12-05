"""PDF statements -> a table (rows of cells) by geometry, for agent/statement.py.

Text extraction alone loses which column a number came from (debit or credit look the same),
so we use word positions:

1. Words are grouped into lines by their vertical position. Page headers/footers (browser
   print margins) are dropped.
2. Hebrew stored in visual order (each word reversed, common in bank PDFs) is detected by
   final letters (ך ם ן ף ץ) appearing at the start of words, and fixed.
3. The column header line is the first line whose phrases classify as date + a money column
   (same keywords as CSV headers, any bank's wording). Each header phrase is an anchor.
4. Every later line becomes a row: each word goes to the cell of the nearest anchor, by its
   horizontal centre. Lines without a date stay as rows too; the table parser attaches them
   to the transaction above as details.

Scanned PDFs (images without text) are not supported and raise ``pdf_no_text``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from agent.budget import BudgetError
from agent.statement import MONEY_FIELDS, Table, classify_header

LINE_TOLERANCE = 3.0  # points: words whose tops differ less than this share a line
PHRASE_GAP = 9.0  # points: header words closer than this form one phrase ("תאריך ערך")
MARGIN_RATIO = 0.028  # top/bottom part of the page treated as print header/footer
MAX_PAGES = 30
_HEBREW = re.compile(r"[֐-׿]")
_FINALS = "ךםןףץ"
_MIRROR = str.maketrans("()[]{}<>", ")(][}{><")

Word = dict[str, Any]


def _is_visual_order(words: list[Word]) -> bool:
    """Hebrew words written backwards start with a final letter; normal ones end with it."""
    starts = ends = 0
    for w in words:
        letters = "".join(ch for ch in w["text"] if _HEBREW.match(ch))
        if len(letters) >= 2:
            starts += letters[0] in _FINALS
            ends += letters[-1] in _FINALS
    return starts > ends


def _fix(text: str, visual: bool) -> str:
    if visual and _HEBREW.search(text):
        return text[::-1].translate(_MIRROR)
    return text


def _lines(words: list[Word]) -> list[list[Word]]:
    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and abs(lines[-1][0]["top"] - word["top"]) <= LINE_TOLERANCE:
            lines[-1].append(word)
        else:
            lines.append([word])
    return lines


def _phrases(line: list[Word], rtl: bool) -> list[tuple[str, float]]:
    """Adjacent words merged into phrases: (text in reading order, x centre)."""
    ordered = sorted(line, key=lambda w: w["x0"])
    groups: list[list[Word]] = []
    for word in ordered:
        if groups and word["x0"] - groups[-1][-1]["x1"] <= PHRASE_GAP:
            groups[-1].append(word)
        else:
            groups.append([word])
    phrases = []
    for group in groups:
        words = reversed(group) if rtl else group
        text = " ".join(w["text"] for w in words)
        phrases.append((text, (group[0]["x0"] + group[-1]["x1"]) / 2))
    return phrases


def _header_anchors(line: list[Word], rtl: bool) -> list[tuple[str, float]] | None:
    phrases = _phrases(line, rtl)
    fields = [classify_header(text) for text, _ in phrases]
    if "date" in fields and any(f in MONEY_FIELDS for f in fields):
        return phrases
    return None


def _row(line: list[Word], anchors: list[tuple[str, float]], rtl: bool) -> list[str]:
    cells: list[list[Word]] = [[] for _ in anchors]
    for word in line:
        centre = (word["x0"] + word["x1"]) / 2
        nearest = min(range(len(anchors)), key=lambda i: abs(anchors[i][1] - centre))
        cells[nearest].append(word)
    return [
        " ".join(w["text"] for w in sorted(c, key=lambda w: w["x0"], reverse=rtl)) for c in cells
    ]


def pdf_rows(path: Path) -> Table:
    """The statement table: first row = header phrases, then one row per text line."""
    try:
        import pdfplumber
    except ImportError as exc:  # pragma: no cover - dependency is in requirements.txt
        raise BudgetError("pdf_unavailable") from exc

    pages: list[tuple[list[Word], float]] = []
    try:
        with pdfplumber.open(str(path)) as pdf:
            for page in pdf.pages[:MAX_PAGES]:
                margin = float(page.height) * MARGIN_RATIO
                words = [
                    w
                    for w in page.extract_words(use_text_flow=False, keep_blank_chars=False)
                    if margin < w["top"] < float(page.height) - margin
                ]
                pages.append((words, float(page.width)))
    except BudgetError:
        raise
    except Exception as exc:  # encrypted, damaged or not really a PDF
        raise BudgetError("pdf_unreadable", path.name) from exc

    all_words = [w for words, _ in pages for w in words]
    if not all_words:
        raise BudgetError("pdf_no_text")
    visual = _is_visual_order(all_words)
    hebrew = sum(1 for w in all_words if _HEBREW.search(w["text"]))
    rtl = hebrew > len(all_words) / 4
    for w in all_words:
        w["text"] = _fix(w["text"], visual)

    anchors: list[tuple[str, float]] | None = None
    table: Table = []
    for words, _width in pages:
        for line in _lines(words):
            if anchors is None:
                anchors = _header_anchors(line, rtl)
                if anchors:
                    table.append([text for text, _ in anchors])
                continue
            if _header_anchors(line, rtl):
                continue  # header repeated on a new page
            table.append(_row(line, anchors, rtl))
    if anchors is not None and rtl:
        table = [list(reversed(row)) for row in table]  # cells in reading order
    if anchors is None:
        # No header line: give the parser plain lines (content analysis / model fallback).
        table = [
            [text for text, _ in _phrases(line, rtl)]
            for words, _ in pages
            for line in _lines(words)
        ]
    return table
