"""Interactive command line: node progress, tool calls, HITL [Y/N/E], help and clear errors."""

from __future__ import annotations

import argparse
import contextlib
import getpass
import json
import os
import sys
import traceback
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

from langchain_core.runnables import RunnableConfig

from agent import __version__
from agent.llm import DEFAULT_MODEL
from agent.statement import find_file
from agent.usage import UsageTracker, format_cost

HELP = """Family Budget Manager – ניהול תקציב משפחתי

  analyze <path>       ניתוח קובץ תנועות בנק/אשראי (CSV או PDF, כל בנק) והכנת דוח
  <שאלה>               שאלה על תקציב הבית או על הקובץ שנטען (לדוגמה: כמה הוצאנו על מזון?)
  new                  שיחה חדשה
  model <id>           החלפת מודל (לדוגמה: model openai/gpt-4o-mini)
  usage                סיכום טוקנים ועלות בשיחה
  summary              ייצוא תקציר השיחה לקובץ טקסט (reports/)
  help / ?             העזרה הזו
  exit                 יציאה

לפני שמירת דוח תופיע בקשת אישור: Y לשמירה, N לביטול, E לשינוי שם הקובץ.
אחרי כל משימה מוצגים מספר הקריאות למודל, הטוקנים והעלות ($)."""

PREVIEW_LINES = 15


def _resource_dir() -> Path:
    """Folder with manifest.json: next to the code, or inside a PyInstaller bundle."""
    bundle = getattr(sys, "_MEIPASS", None)
    return Path(bundle) if bundle else Path(__file__).resolve().parent.parent


def manifest_default_model() -> str:
    try:
        data = json.loads((_resource_dir() / "manifest.json").read_text(encoding="utf-8"))
        return str(data["runtime"]["default_model"])
    except (OSError, ValueError, KeyError):
        return DEFAULT_MODEL


def load_env(path: Path = Path(".env")) -> None:
    """Read KEY=VALUE lines from .env without overriding the real environment."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            value = value.strip().strip("\"'")
            if value:
                os.environ.setdefault(key.strip(), value)


def ensure_api_key(interactive: bool = True) -> bool:
    """Make sure OPENROUTER_API_KEY is set; ask for it (not saved to disk) if missing."""
    if os.environ.get("OPENROUTER_API_KEY"):
        return True
    if not interactive or not sys.stdin.isatty():
        return False
    try:
        key = getpass.getpass("OpenRouter API key (לא נשמר לדיסק): ").strip()
    except (EOFError, KeyboardInterrupt):
        return False
    if key:
        os.environ["OPENROUTER_API_KEY"] = key
    return bool(key)


def describe_error(exc: BaseException) -> str:
    """Map common failures to a short, clear message."""
    status = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None
    )
    name = type(exc).__name__
    text = str(exc)
    detail = _provider_message(exc)
    if detail:
        text = f"{text} – {detail}"
    if status == 401 or "AuthenticationError" in name:
        return "מפתח OpenRouter לא תקין (401). בדקו את OPENROUTER_API_KEY."
    if status == 402 or "Insufficient credits" in text:
        return "אין מספיק קרדיט בחשבון OpenRouter (402)."
    if status == 429 or "RateLimitError" in name:
        return "יש עומס על המודל (429). נסו שוב בעוד רגע או החליפו מודל עם model <id>."
    if status == 404 or "NotFoundError" in name:
        return "המודל לא נמצא ב-OpenRouter (404). בדקו את מזהה המודל."
    if "APIConnectionError" in name or "ConnectError" in name or "Timeout" in name:
        return "אין חיבור ל-OpenRouter. בדקו את החיבור לאינטרנט."
    if isinstance(exc, KeyError) and "OPENROUTER_API_KEY" in text:
        return "חסר מפתח OPENROUTER_API_KEY."
    return f"{name}: {text}"


def _provider_message(exc: BaseException) -> str:
    """The error text OpenRouter/the provider returned (hidden behind "Error code: 400")."""
    body = getattr(exc, "body", None)
    parts: list[str] = []
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict):
            parts.append(str(error.get("message", "")))
            metadata = error.get("metadata")
            if isinstance(metadata, dict):
                parts += [str(metadata.get(k, "")) for k in ("provider_name", "raw")]
        else:
            parts.append(str(error))
    elif body:
        parts.append(str(body))
    message = getattr(exc, "message", "")
    if not any(parts) and message and message not in str(exc):
        parts.append(str(message))
    return " | ".join(p for p in parts if p)[:500]


def _suggest(path: Path) -> str:
    """List statement files that do exist in that folder, newest first."""
    folder = path.parent
    if not folder.is_dir():
        return f"\nהתיקייה לא קיימת: {folder}"
    files = sorted(
        (f for f in folder.iterdir() if f.suffix.lower() in (".csv", ".pdf") and f.is_file()),
        key=lambda f: f.stat().st_mtime,
        reverse=True,
    )[:8]
    if not files:
        return f"\nאין קבצי CSV או PDF בתיקייה {folder}"
    names = "\n".join(f"  {f.name}" for f in files)
    return f"\nקבצים שנמצאו בתיקייה:\n{names}\n(אפשר גם לגרור את הקובץ לטרמינל כדי להדביק את הנתיב)"


def normalise_analyze_command(text: str) -> tuple[str, str | None]:
    """'analyze <path>' -> (message for the graph, error). Checks the file exists first."""
    raw = text[len("analyze") :].strip().strip("\"'")
    if not raw:
        return "", "חסר נתיב לקובץ. לדוגמה: analyze samples/transactions_sample.csv"
    path = find_file(Path(os.path.expandvars(os.path.expanduser(raw))))
    if not path.is_file():
        return "", f"הקובץ לא נמצא: {path}{_suggest(path)}"
    if path.suffix.lower() not in (".csv", ".pdf"):
        return "", "אפשר לנתח קבצי CSV או PDF של תנועות בנק או אשראי"
    return f'נתח את הקובץ "{path.resolve()}"', None


class Session:
    """One CLI conversation: compiled graph, thread id, model and token counters."""

    def __init__(self, model: str, debug: bool = False) -> None:
        from langgraph.checkpoint.memory import InMemorySaver

        from agent.graph import builder

        self.graph = builder.compile(checkpointer=InMemorySaver())
        self.model = model
        self.debug = debug
        self.thread_id = str(uuid.uuid4())
        self.usage = UsageTracker(model)  # whole session
        self._task_usage = UsageTracker(model)  # current task (one user message)
        self._seen: set[str] = set()
        self._report_shown = False  # the full report was just printed: no need for a preview

    @property
    def config(self) -> RunnableConfig:
        return {
            "configurable": {"thread_id": self.thread_id, "model": self.model},
            "callbacks": [self._task_usage],
        }

    @property
    def input_tokens(self) -> int:
        return int(self.usage.totals(online=False)["input_tokens"])

    @property
    def output_tokens(self) -> int:
        return int(self.usage.totals(online=False)["output_tokens"])

    def new(self) -> None:
        self.thread_id = str(uuid.uuid4())
        self._seen.clear()

    def ask(self, text: str) -> None:
        self._task_usage = UsageTracker(self.model)
        try:
            self.run({"messages": [("user", text)]})
        finally:
            self.usage.add(self._task_usage)
            totals = self._task_usage.totals()
            if totals["calls"]:
                print(f"[COST] {format_cost(totals)}")

    def messages(self) -> list[Any]:
        state = self.graph.get_state(self.config)
        return list((state.values or {}).get("messages", []))

    def export_summary(self) -> Path:
        from agent.conversation import export_summary

        tracker = UsageTracker(self.model)
        config = {"configurable": {"model": self.model}, "callbacks": [tracker]}
        path = export_summary(self.messages(), config, format_cost(self.usage.totals()))
        self.usage.add(tracker)
        return path

    def run(self, payload: Any) -> None:
        from langgraph.types import Command

        resume: dict[str, Any] | None = None
        stream = self.graph.stream(payload, self.config, stream_mode=["tasks", "updates"])
        for mode, data in cast(Iterator[tuple[str, dict[str, Any]]], stream):
            if mode == "tasks":
                if "result" not in data:  # a task without a result is a node that just started
                    print(f"[INFO] Entering Node: {data['name']}")
                continue
            for node, update in data.items():
                if node == "__interrupt__":
                    resume = self.ask_approval(update[0].value)
                    continue
                self.show(update)
        if resume is not None:
            self.run(Command(resume=resume))

    def show(self, update: Any) -> None:
        for message in (update or {}).get("messages", []) if isinstance(update, dict) else []:
            if getattr(message, "id", None) and message.id in self._seen:
                continue
            if getattr(message, "id", None):
                self._seen.add(message.id)
            if message.type == "ai":
                for call in getattr(message, "tool_calls", []) or []:
                    args = ", ".join(f"{k}={v!r}" for k, v in (call.get("args") or {}).items())
                    print(f"[TOOL] {call['name']}({args})")
                text = message.content if isinstance(message.content, str) else ""
                if text.strip():
                    print(text)
                    self._report_shown = "###" in text

    def ask_approval(self, request: dict[str, Any]) -> dict[str, Any]:
        details = request.get("details") or {}
        print(f"[APPROVAL] {request.get('action')} -> {details.get('path', '')}")
        preview = str(details.get("preview", ""))
        if preview and not self._report_shown:
            print("-" * 40)
            print("\n".join(preview.splitlines()[:PREVIEW_LINES]))
            print("-" * 40)
        self._report_shown = False
        while True:
            try:
                answer = input("Approve? [Y/N/E] ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return {"approved": False}
            if answer in ("y", "yes", "כ", "כן"):
                return {"approved": True}
            if answer in ("n", "no", "ל", "לא"):
                return {"approved": False}
            if answer in ("e", "edit"):
                name = input("שם קובץ חדש (בתוך reports/): ").strip()
                return {"approved": True, "edited": name} if name else {"approved": True}
            print("נא להקליד Y, N או E")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="budget-agent",
        description="Family Budget Manager – household budget agent (LangGraph + OpenRouter)",
    )
    parser.add_argument("--model", help="OpenRouter model id (default: from manifest.json)")
    parser.add_argument("--debug", action="store_true", help="show full tracebacks")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    # Arrow keys and history in input() on macOS/Linux (readline is missing on Windows).
    with contextlib.suppress(ImportError):
        import readline  # noqa: F401
    load_env()
    if not ensure_api_key():
        print(
            "[ERROR] OPENROUTER_API_KEY חסר. הגדירו משתנה סביבה או קובץ .env (ראו .env.example).",
            file=sys.stderr,
        )
        return 1
    session = Session(args.model or manifest_default_model(), debug=args.debug)
    from agent.conversation import langsmith_status

    print(f"Family Budget Manager {__version__} · model: {session.model}")
    print(f"[INFO] LangSmith tracing: {langsmith_status()} · RAG: budget guides (BM25)")
    print("הקלידו help לעזרה.")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        command = text.split(maxsplit=1)[0].lower()
        if command in ("exit", "quit", "יציאה"):
            return 0
        if command in ("help", "?", "עזרה"):
            print(HELP)
            continue
        if command == "new":
            session.new()
            print("[INFO] שיחה חדשה")
            continue
        if command == "model":
            parts = text.split(maxsplit=1)
            if len(parts) == 2:
                session.model = parts[1].strip()
            print(f"[INFO] model: {session.model}")
            continue
        if command == "usage":
            print(f"[USAGE] session: {format_cost(session.usage.totals())}")
            continue
        if command in ("summary", "תקציר"):
            try:
                print(f"[INFO] תקציר השיחה נשמר: {session.export_summary().as_posix()}")
            except Exception as exc:
                print(f"[ERROR] {describe_error(exc)}", file=sys.stderr)
            continue
        if command == "analyze":
            text, error = normalise_analyze_command(text)
            if error:
                print(f"[ERROR] {error}", file=sys.stderr)
                continue
        try:
            session.ask(text)
        except KeyboardInterrupt:
            print("\n[INFO] בוטל")
        except Exception as exc:  # show errors clearly instead of a traceback
            print(f"[ERROR] {describe_error(exc)}", file=sys.stderr)
            if session.debug:
                traceback.print_exc()


if __name__ == "__main__":
    raise SystemExit(main())
