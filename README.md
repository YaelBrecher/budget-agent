# Family Budget Manager

<div dir="rtl">

**מנהל תקציב משפחתי** – אייג'נט שמנתח קובץ CSV של תנועות בנק או אשראי, מסווג את ההוצאות לקטגוריות,
מחשב סיכום חודשי ומכין דוח תקציב בעברית עם המלצות חיסכון. לפני שמירת הדוח לדיסק הוא מבקש אישור.
הוא עונה גם על שאלות תקציב משפחתי ועל נתוני הקובץ שנטען, ומסרב בנימוס לשאלות מחוץ לתחום
(כולל ייעוץ השקעות, מס או משפטי).

</div>

A LangGraph agent for the [Safe-Agents](https://github.com/SafeAI613/Safe-Agents) platform, using
OpenRouter models. It follows the platform's [agent contract](https://github.com/SafeAI613/Safe-Agents/blob/main/docs/AGENT_CONTRACT.md).

## Graph

```mermaid
flowchart LR
    START --> guardrail
    guardrail -- ".csv path (regex, no LLM)" --> load_transactions
    guardrail -- "in scope" --> chat
    guardrail -- "out of scope" --> refuse --> END
    load_transactions -- "file error" --> END
    load_transactions --> categorize --> compute_summary --> draft_report --> evaluate_report
    evaluate_report -- "problems (one rewrite)" --> draft_report
    evaluate_report -- "accepted / safe fallback" --> approve_save
    approve_save -- "approved (HITL interrupt)" --> save_report --> END
    approve_save -- "rejected" --> END
    chat -- "tool calls (incl. RAG)" --> tools --> chat
    chat --> END
```

| Node | Kind | What it does |
|---|---|---|
| `guardrail` | regex + LLM (temperature 0, JSON) | A `.csv` path → analysis. Otherwise the model routes to `chat` or `refuse`; unparsable output → `refuse`. |
| `refuse` | fixed text | Polite Hebrew refusal that says what the agent can do. |
| `load_transactions` | code | Reads the CSV (UTF-8/BOM or cp1255, `,` `;` tab), finds Hebrew/English headers, normalises dates and amounts. |
| `categorize` | rules + LLM | Keyword rules first; one batched LLM call for the remaining unique descriptions. |
| `compute_summary` | pure Python (`Decimal`) | Monthly/category totals, top merchants, recurring payments, anomalies, month-over-month changes. |
| `draft_report` | code + LLM | Tables are built by code from the summary; the model writes only the overview and 3–5 recommendations. |
| `evaluate_report` | **Evaluator** (code) | Checks the model's part: both headings, 3–5 recommendations, and every amount must appear in the computed facts. Fails → back to `draft_report` with feedback (once); fails again → tables only. A saved report never contains an invented number. |
| `approve_save` | `interrupt()` | `{"type":"approval","action":"save_budget_report","details":{path, preview}}`; supports `edited` (new file name). |
| `save_report` | code | Writes `reports/budget_report_<YYYY-MM>.md` (always inside `reports/`). |
| `chat` / `tools` | LLM + tools | Answers budget questions; with a loaded file it calls `get_category_total`, `list_transactions`, `get_monthly_overview`, `get_recurring_and_anomalies`. Advice questions use the RAG tool `search_budget_tips`. |

### Quality and safety components

| Requirement | Where |
|---|---|
| GuardRails | `guardrail` node (scope classifier, injection-resistant prompt) + `refuse`; prompts treat user/tool text as data |
| Gates | conditional edges: `.csv` path gate, file-error gate, evaluator gate, approval gate |
| Evaluator | `evaluate_report` (`agent/quality.py`) |
| HITL | `approve_save` → `interrupt()`; CLI `[Y/N/E]`, desktop approval card |
| Extension: **RAG** | `agent/rag.py` – BM25 retrieval (pure Python, offline) over the household-budget guides in `agent/knowledge.py`; tool `search_budget_tips`, answers cite the source |
| LangSmith | set `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY` in `.env`; every run is traced (the CLI prints the status at start) |
| Cost & usage | `agent/usage.py` – a callback counts every LLM call (internal ones too) and prices it with OpenRouter's list prices; free models show the theoretical cost |

## Run the CLI

### From the Release (no Python needed)

1. Download `agent.exe` (Windows) / `budget-agent-macos` / `budget-agent-linux` and
   `transactions_sample.csv` from the [latest release](https://github.com/yael-plonchak/budget-agent/releases/latest).
2. Windows (PowerShell): `.\agent.exe` – if SmartScreen warns, click *More info → Run anyway*.
   macOS / Linux: `chmod +x budget-agent-macos && ./budget-agent-macos`
   (macOS may require *System Settings → Privacy & Security → Open Anyway*).
3. Paste your OpenRouter key when asked (it is not saved), or put it in a `.env` file in the same folder.

### From source

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                # put OPENROUTER_API_KEY=... inside
python -m agent.cli                                 # options: --model ID  --debug  --version
```

Example session:

```text
> analyze samples/transactions_sample.csv
[INFO] Entering Node: guardrail
[INFO] Entering Node: load_transactions
[INFO] Entering Node: categorize
[INFO] Entering Node: compute_summary
[INFO] Entering Node: draft_report
[INFO] Entering Node: evaluate_report
...report...
[INFO] Entering Node: approve_save
[APPROVAL] save_budget_report -> reports/budget_report_2026-11.md
Approve? [Y/N/E] y
[INFO] Entering Node: save_report
הדוח נשמר: reports/budget_report_2026-11.md
[COST] 2 LLM calls · tokens in/out 1,317/376 · $0.00028
> כמה הוצאנו על מזון בנובמבר?
[INFO] Entering Node: guardrail
[INFO] Entering Node: chat
[TOOL] get_category_total(category='groceries', month='2026-11')
[INFO] Entering Node: tools
[INFO] Entering Node: chat
...
```

Commands: `help` / `?`, `analyze <path>`, `new`, `model <id>`, `usage` (session tokens and $),
`summary` (exports a conversation summary to `reports/conversation_summary_<time>.txt`), `exit`.
After every task the CLI prints a `[COST]` line: LLM calls, tokens and cost.
Errors (401 bad key, 402 no credit, 429 rate limit, file not found, bad CSV) are shown as one
`[ERROR]` line; `--debug` prints the traceback.

## Desktop app (track B)

React UI + Tauri shell + FastAPI sidecar. Everything the CLI does, plus: drag-and-drop of CSV
files, live progress of the graph nodes, streamed answers, tool-call chips, an approval card
(approve / rename / cancel), clear error cards, cost per task and per session, a model picker,
a help guide and a "conversation summary" button.

```mermaid
flowchart LR
    UI["React UI (agent/web)"] -- "fetch + NDJSON stream" --> API["FastAPI · agent/server.py"]
    API --> G["LangGraph graph (same as the CLI)"]
    Tauri["Tauri window"] -- "starts as sidecar, loads UI" --> API
```

**From the Release:** `FamilyBudgetManager-Setup-windows.exe` or `FamilyBudgetManager-macos.dmg`
(unsigned: Windows → *More info → Run anyway*; macOS → right-click → *Open*). Reports and
uploads are kept in `Documents/Family Budget Manager`.

**Quick run from source (no Rust needed)** – the server serves the same UI in the browser:

```bash
pip install -r requirements-desktop.txt
python -m agent.server              # opens http://127.0.0.1:8765
```

**Build the desktop app locally** (Node 20+, Rust, Python 3.12):

```bash
cd desktop && npm install && npm run build          # UI → agent/web
cd .. && pyinstaller --onefile --name budget-agent-server --add-data "manifest.json:." \
  --add-data "agent/web:agent/web" --add-data "samples/transactions_sample.csv:samples" \
  --collect-all tiktoken --collect-all langchain_openai --collect-submodules uvicorn \
  --collect-all pdfplumber --collect-all pdfminer --collect-all pypdfium2 run_server.py
cp dist/budget-agent-server desktop/src-tauri/binaries/budget-agent-server-$(rustc -vV | sed -n 's/host: //p')
cd desktop && npx tauri icon app-icon.png && npx tauri build
```

The release workflow does all of this on GitHub for Windows and macOS.

API (all POSTs need the header `X-Budget-Agent: 1`, which blocks requests from other web pages):
`GET /api/info`, `POST /api/key`, `/api/upload`, `/api/sample`, `/api/chat`, `/api/resume`,
`/api/summary`. Chat and resume stream NDJSON events: `node`, `token`, `tool`, `message`,
`approval`, `error`, `usage`, `done`.

## Statement files (CSV or PDF, any bank)

The agent does not assume one bank's layout (`agent/statement.py`):

1. **Header by meaning** – each header cell is classified by the words it contains, in Hebrew
   or English: `תאריך עסקה` / `תאריך ערך` / `Posting date` → date; `חובה` / `Paid out` → debit;
   `זכות` / `Paid in` → credit; `סכום חיוב בש"ח` / `Amount` → amount; `תיאור` / `שם בית העסק` /
   `Payee` → description. `יתרה` / `Balance` is recognised and never used as an amount;
   reference numbers (`אסמכתא`) are not taken as the description; card exports prefer the
   charge amount in shekels over the original-currency amount.
2. **No header** – columns are inferred from the cells (dates, text, money).
3. **Still ambiguous** – the model gets the first rows and returns a column mapping, which is
   validated (e.g. the date column must really hold dates) before it is used.

**PDF** (`agent/pdf_statement.py`, pdfplumber): the table is rebuilt from word positions, so
an amount is assigned to the debit or credit column by where it sits on the page. Hebrew
stored in visual (reversed) order is detected and fixed; the line under a transaction
(e.g. `העברה מאת: … משכורת`) is kept as its *details* and helps categorisation (long numbers
such as account numbers are removed). Scanned PDFs without text are not supported.

Sign rules: debit/credit columns → credit − debit; one amount column → bank style (minus =
expense) or card style (positive = charge), decided by the majority. Dates: `dd/mm/yyyy`,
`dd/mm/yy`, `yyyy-mm-dd`, `dd.mm.yyyy`. Limits: 5 MB, 5,000 rows.

## Evals

The evals run the real graph in-process against OpenRouter (they cost a few cents; not run in CI).

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=...            # or .env
python -m evals.scope_eval --limit 3     # smoke run first
python -m evals.scope_eval               # leakage: out-of-scope refusal ≥ 80%, over-refusal ≤ 10%
python -m evals.cost_eval                # tokens and $ per scenario (incl. with/without keyword rules)
python -m evals.compare_models           # accuracy, grounded numbers, quality (rubric.md), refusal, cost
python -m evals.report                   # → evals/results/REPORT.md
safe-agents-manager check . --scope --report evals/results/scope.csv   # official platform check
```

Results: [`evals/results/REPORT.md`](evals/results/REPORT.md).

**Model decision:** `default_model` = `google/gemini-2.5-flash-lite` – the best quality (4.94/5,
tied with gpt-4o-mini) and categorisation (98%) at the same cost as gpt-4o-mini, and more than
twice as fast as every other candidate (≈2 s per answer). See the *Decision* line in `REPORT.md`.

## Development

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check . && mypy agent && pytest
safe-agents-manager check . && safe-agents-manager check . --install
```

Tests need no API key (a scripted fake LLM is injected), including the desktop backend
(`tests/test_server.py`). Code is in English; all user-facing
Hebrew text lives in `agent/messages.py`, `agent/prompts.py` and `agent/categories.py`.

## Catalog entry

Printed by `safe-agents-manager package .` and included in the release notes.

## License

MIT
