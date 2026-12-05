"""Read bank and credit-card statements of any layout (CSV or PDF) into transactions.

Every bank names and orders its columns differently, so nothing here depends on one layout:

1. **Header matching by meaning** – a header cell is classified by keywords it *contains*
   (e.g. "תאריך ערך", "Posting date" -> date; "סכום חיוב בש\"ח" -> amount; "יתרה" -> balance,
   which is never treated as an amount). Works for Hebrew and English.
2. **Content analysis** – no recognisable header: the columns are inferred from the cells
   (the column that parses as dates, the text column, the money columns).
3. **Model fallback** – still ambiguous: an optional ``resolver`` (the graph passes an LLM call)
   gets the first rows and returns the column mapping, which is validated before use.

PDF statements are turned into the same table by geometry (see ``pdf_rows``), then go through
the same three steps. Sign rules: debit/credit columns -> credit minus debit; a single amount
column -> bank style (minus = expense) or card style (positive = charge) by majority.
"""

from __future__ import annotations

import csv
import io
import re
import unicodedata
from collections.abc import Callable, Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from agent.budget import (
    CENT,
    MAX_FILE_BYTES,
    MAX_ROWS,
    BudgetError,
    Transaction,
    decode_bytes,
    parse_amount,
    parse_date,
)

Table = list[list[str]]
Columns = dict[str, int]
# (rows) -> {"header_row": int | None, "date": int, "description": int, "amount"/"debit"/"credit"}
ColumnResolver = Callable[[Table], dict[str, Any] | None]

SUPPORTED_SUFFIXES = (".csv", ".pdf")
HEADER_SEARCH_ROWS = 25
RESOLVER_SAMPLE_ROWS = 15
MONEY_FIELDS = ("amount", "debit", "credit")
DETAILS_MAX_CHARS = 70

# Keywords a header *contains*, checked in this order (first match wins). Balance comes first
# so "יתרה" is never mistaken for an amount; debit/credit before amount so "סכום בחובה" is debit.
HEADER_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("balance", ("יתרה", "balance")),
    ("date", ("תאריך", "יום ערך", "date")),
    ("debit", ("חובה", "debit", "withdrawal", "paid out", "money out", "הוצאה")),
    ("credit", ("זכות", "זיכוי", "credit", "deposit", "paid in", "money in", "הכנסה")),
    ("amount", ("סכום", "amount", "sum", "חיוב", "₪", 'ש"ח', "total", "value")),
    (
        "description",
        (
            "תיאור",
            "תאור",
            "פרטים",
            "עסק",
            "שם",
            "פעולה",
            "מוטב",
            "description",
            "merchant",
            "payee",
            "details",
            "narrative",
            "memo",
            "name",
        ),
    ),
)
# Among several columns of one kind, prefer these words (card exports: "סכום חיוב" is the
# amount in shekels, "סכום עסקה" may be in a foreign currency).
PREFERRED: dict[str, tuple[str, ...]] = {
    "amount": ("חיוב", "₪", 'ש"ח', "charge", "ils"),
    "date": ("עסקה", "רכישה", "פעולה", "transaction"),
    "description": ("עסק", "תיאור", "תאור", "merchant", "description"),
}
AVOIDED: dict[str, tuple[str, ...]] = {
    "amount": ("מקור", "original", "מטבע", "currency", "עמלה", "fee"),
    "description": ("אסמכתא", "reference", "מספר", "קטגוריה", "category", "הערות", "notes"),
}

_LETTERS = re.compile(r"[A-Za-z֐-׿]")
_MONEY = re.compile(r"^\(?-?[₪$€]?(?:\d{1,3}(?:,\d{3})+|\d{1,7})(?:\.\d{1,2})?-?\)?$")


# -- step 1: headers -----------------------------------------------------------------------


def normalise_cell(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").replace("﻿", "").strip().strip("\"'")).lower()


def classify_header(value: str) -> str | None:
    text = normalise_cell(value)
    if not text or len(text) > 40:
        return None
    for field, keywords in HEADER_KEYWORDS:
        if any(k in text for k in keywords):
            return field
    return None


def _rank(field: str, header: str) -> int:
    text = normalise_cell(header)
    score = 0
    if any(k in text for k in PREFERRED.get(field, ())):
        score += 2
    if any(k in text for k in AVOIDED.get(field, ())):
        score -= 3
    return score


def map_header(row: Sequence[str]) -> Columns | None:
    """Columns from one header row, or None when the row is not a usable header."""
    candidates: dict[str, list[int]] = {}
    for index, cell in enumerate(row):
        field = classify_header(cell)
        if field:
            candidates.setdefault(field, []).append(index)
    columns: Columns = {}
    for field, indexes in candidates.items():
        if field == "balance":
            continue
        best = max(indexes, key=lambda i: (_rank(field, row[i]), -i))
        if field == "description" and _rank(field, row[best]) < 0:
            continue
        columns[field] = best
    if "date" in columns and any(f in columns for f in MONEY_FIELDS):
        return columns
    return None


# -- step 2: content -----------------------------------------------------------------------


def _rate(rows: Table, index: int, test: Callable[[str], bool]) -> float:
    cells = [r[index] for r in rows if index < len(r) and r[index].strip()]
    return sum(1 for c in cells if test(c)) / len(rows) if rows else 0.0


def _is_money(cell: str) -> bool:
    return bool(_MONEY.match(cell.strip().replace(" ", ""))) and parse_amount(cell) is not None


def infer_columns(rows: Table) -> Columns | None:
    """Guess columns from cell contents when no header was recognised."""
    data = [r for r in rows if any(parse_date(c) for c in r)][:200]
    if len(data) < 2:
        return None
    width = max(len(r) for r in data)
    date_rates = [_rate(data, i, lambda c: parse_date(c) is not None) for i in range(width)]
    date_col = max(range(width), key=lambda i: date_rates[i])
    if date_rates[date_col] < 0.6:
        return None
    money = [i for i in range(width) if i != date_col and _rate(data, i, _is_money) >= 0.25]
    texts = [
        i
        for i in range(width)
        if i != date_col
        and i not in money
        and _rate(data, i, lambda c: bool(_LETTERS.search(c))) > 0.5
    ]
    if not money or not texts:
        return None
    description = max(
        texts,
        key=lambda i: sum(len(_LETTERS.findall(r[i])) for r in data if i < len(r)),
    )
    columns: Columns = {"date": date_col, "description": description}
    if len(money) == 1:
        columns["amount"] = money[0]
        return columns
    # Two money columns that are rarely filled together are debit/credit; a column filled on
    # every row next to them is the running balance. Which one is debit is ambiguous -> None.
    return None


# -- step 3: validation of the model's answer ----------------------------------------------


def _validated(mapping: dict[str, Any] | None, rows: Table) -> tuple[Columns, int] | None:
    if not isinstance(mapping, dict):
        return None
    width = max((len(r) for r in rows), default=0)
    columns: Columns = {}
    for field in ("date", "description", *MONEY_FIELDS):
        value = mapping.get(field)
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < width:
            columns[field] = value
    header = mapping.get("header_row")
    start = header + 1 if isinstance(header, int) and 0 <= header < len(rows) else 0
    if "date" not in columns or not any(f in columns for f in MONEY_FIELDS):
        return None
    if _rate(rows[start:], columns["date"], lambda c: parse_date(c) is not None) < 0.3:
        return None  # the model pointed at a column that does not hold dates
    return columns, start


# -- table -> transactions -----------------------------------------------------------------


def find_columns(rows: Table, resolver: ColumnResolver | None = None) -> tuple[Columns, int]:
    """(columns, first data row index) using header, then content, then the resolver."""
    for index, row in enumerate(rows[:HEADER_SEARCH_ROWS]):
        columns = map_header(row)
        if columns:
            if "description" not in columns:
                inferred = infer_columns(rows[index + 1 :])
                if inferred:
                    columns["description"] = inferred["description"]
            return columns, index + 1
    inferred = infer_columns(rows)
    if inferred:
        return inferred, 0
    if resolver is not None:
        validated = _validated(resolver(rows[:RESOLVER_SAMPLE_ROWS]), rows)
        if validated:
            return validated
    raise BudgetError("no_columns")


def _clean_details(text: str) -> str:
    text = re.sub(r"\d[\d\-/]{3,}", "", text)  # account and reference numbers
    text = re.sub(r"\s+", " ", text).strip(" -:|")
    return text[:DETAILS_MAX_CHARS]


def rows_to_transactions(rows: Table, columns: Columns, start: int) -> list[Transaction]:
    data_rows = rows[start:]
    if len(data_rows) > MAX_ROWS:
        raise BudgetError("too_many_rows", str(len(data_rows)))

    def cell(row: list[str], field: str) -> str:
        index = columns.get(field)
        return row[index] if index is not None and index < len(row) else ""

    # (date, description, amount, from_single_column, details)
    parsed: list[tuple[date, str, Decimal, bool, str]] = []
    for row in data_rows:
        day = parse_date(cell(row, "date"))
        if day is None:
            # A line without a date right after a transaction holds its details
            # (e.g. "העברה מאת: ... משכורת"). Totals and footers have amounts: skipped.
            text = " ".join(c for c in row if c.strip())
            has_money = any(_is_money(c) for c in row)
            if parsed and text and not has_money and not parsed[-1][4]:
                details = _clean_details(text)
                last = parsed[-1]
                parsed[-1] = (last[0], last[1], last[2], last[3], details)
            continue
        description = re.sub(r"\s+", " ", cell(row, "description")).strip() or "ללא תיאור"
        debit = parse_amount(cell(row, "debit")) if "debit" in columns else None
        credit = parse_amount(cell(row, "credit")) if "credit" in columns else None
        if debit or credit:
            amount = (credit or Decimal(0)) - abs(debit or Decimal(0))
            parsed.append((day, description, amount, False, ""))
            continue
        single = parse_amount(cell(row, "amount")) if "amount" in columns else None
        if single is not None:
            parsed.append((day, description, single, True, ""))

    if not parsed:
        raise BudgetError("no_rows")
    singles = [a for _, _, a, is_single, _ in parsed if is_single and a != 0]
    card_style = bool(singles) and sum(1 for a in singles if a > 0) > len(singles) / 2
    transactions = [
        Transaction(
            date=day.isoformat(),
            description=description,
            amount=(-amount if (is_single and card_style) else amount).quantize(CENT),
            details=details,
        )
        for day, description, amount, is_single, details in parsed
        if amount != 0
    ]
    transactions.sort(key=lambda t: t.date)
    return transactions


def parse_table(rows: Table, resolver: ColumnResolver | None = None) -> list[Transaction]:
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        raise BudgetError("empty_file")
    columns, start = find_columns(rows, resolver)
    return rows_to_transactions(rows, columns, start)


# -- CSV -----------------------------------------------------------------------------------


def csv_rows(text: str) -> Table:
    sample = text[:4096]
    try:
        dialect: type[csv.Dialect] | csv.Dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    return [row for row in csv.reader(io.StringIO(text), dialect) if any(c.strip() for c in row)]


def parse_csv_text(text: str, resolver: ColumnResolver | None = None) -> list[Transaction]:
    return parse_table(csv_rows(text), resolver)


# -- entry point ---------------------------------------------------------------------------


def find_file(path: Path) -> Path:
    """The path as typed, or the same name in another Unicode form (macOS stores Hebrew file
    names decomposed, a pasted name may be composed) or with different letter case."""
    if path.is_file() or not path.parent.is_dir():
        return path
    wanted = unicodedata.normalize("NFC", path.name).casefold()
    for candidate in path.parent.iterdir():
        if unicodedata.normalize("NFC", candidate.name).casefold() == wanted:
            return candidate
    return path


def read_transactions(
    path: str | Path, resolver: ColumnResolver | None = None
) -> list[Transaction]:
    """Read a CSV or PDF statement from disk."""
    file = find_file(Path(path))
    if not file.is_file():
        raise BudgetError("file_not_found", str(file))
    suffix = file.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise BudgetError("not_supported", str(file))
    if file.stat().st_size > MAX_FILE_BYTES:
        raise BudgetError("file_too_large", str(file))
    if suffix == ".pdf":
        from agent.pdf_statement import pdf_rows

        return parse_table(pdf_rows(file), resolver)
    return parse_table(csv_rows(decode_bytes(file.read_bytes())), resolver)
