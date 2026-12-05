"""FastAPI backend for the desktop app (track B). The Tauri shell starts it as a sidecar;
it can also run alone: ``python -m agent.server`` opens the UI in the browser.

Same LangGraph graph as the CLI. Each request streams NDJSON events:
  {"type": "node", "name"}            a node started (live progress)
  {"type": "token", "text"}           chat answer tokens as they arrive
  {"type": "tool", "name", "args"}    the model called a tool (incl. the RAG search)
  {"type": "message", "content"}      a complete assistant message (Markdown)
  {"type": "approval", ...}           HITL: the graph paused before saving a report
  {"type": "error", "message"}        a clear, Hebrew error message
  {"type": "usage", "task", "session"} calls, tokens and cost
  {"type": "done"}
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys
import threading
import uuid
import webbrowser
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, AIMessageChunk
from pydantic import BaseModel, Field

from agent import __version__
from agent.cli import _resource_dir, describe_error, load_env, manifest_default_model
from agent.conversation import export_summary, langsmith_status
from agent.tools import CHAT_TOOLS, safe_report_name
from agent.usage import UsageTracker, format_cost

DEFAULT_PORT = 8765
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
UPLOADS_DIR = Path("uploads")
CLIENT_HEADER = "x-budget-agent"  # custom header: blocks cross-site requests from web pages


# -- state ---------------------------------------------------------------------------------


@dataclass
class Thread:
    model: str
    usage: UsageTracker


_graph: Any = None
_graph_lock = threading.Lock()
_threads: dict[str, Thread] = {}


def graph() -> Any:
    global _graph
    with _graph_lock:
        if _graph is None:
            from langgraph.checkpoint.memory import InMemorySaver

            from agent.graph import builder

            _graph = builder.compile(checkpointer=InMemorySaver())
        return _graph


def _manifest() -> dict[str, Any]:
    try:
        data = json.loads((_resource_dir() / "manifest.json").read_text(encoding="utf-8"))
        return dict(data)
    except (OSError, ValueError):
        return {}


def _thread(thread_id: str, model: str | None = None) -> Thread:
    if thread_id not in _threads:
        first = model or manifest_default_model()
        _threads[thread_id] = Thread(first, UsageTracker(first))
    thread = _threads[thread_id]
    if model:
        thread.model = model
    return thread


# -- events --------------------------------------------------------------------------------


def _line(event: dict[str, Any]) -> str:
    return json.dumps(event, ensure_ascii=False, default=str) + "\n"


def _events(mode: str, data: Any) -> Iterator[dict[str, Any]]:
    """Translate one LangGraph stream item into UI events."""
    if mode == "tasks":
        if "result" not in data:  # a task without a result is a node that just started
            yield {"type": "node", "name": data["name"]}
        return
    if mode == "messages":
        chunk, meta = data
        tags = meta.get("tags") or []
        if (
            isinstance(chunk, AIMessageChunk)
            and meta.get("langgraph_node") == "chat"
            and "nostream" not in tags
            and isinstance(chunk.content, str)
            and chunk.content
        ):
            yield {"type": "token", "text": chunk.content}
        return
    for node, update in (data or {}).items():
        if node == "__interrupt__":
            yield {"type": "approval", **dict(update[0].value)}
            continue
        if not isinstance(update, dict):
            continue
        for message in update.get("messages", []):
            if not isinstance(message, AIMessage):
                continue
            for call in message.tool_calls or []:
                yield {"type": "tool", "name": call["name"], "args": call.get("args") or {}}
            if isinstance(message.content, str) and message.content.strip():
                yield {"type": "message", "node": node, "content": message.content}


def run_stream(payload: Any, thread_id: str, model: str | None = None) -> Iterator[str]:
    """Run the graph for one user turn (or one approval) and stream NDJSON lines."""
    thread = _thread(thread_id, model)
    task = UsageTracker(thread.model)
    config = {
        "configurable": {"thread_id": thread_id, "model": thread.model},
        "callbacks": [task],
    }
    try:
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise KeyError("OPENROUTER_API_KEY")
        stream = graph().stream(payload, config, stream_mode=["tasks", "updates", "messages"])
        for mode, data in stream:
            for event in _events(mode, data):
                yield _line(event)
    except Exception as exc:  # shown as a clear message in the UI, never a traceback
        yield _line({"type": "error", "message": describe_error(exc)})
    thread.usage.add(task)
    yield _line(
        {
            "type": "usage",
            "model": thread.model,
            "task": task.totals(),
            "session": thread.usage.totals(),
        }
    )
    yield _line({"type": "done"})


# -- API -----------------------------------------------------------------------------------


def require_client(x_budget_agent: str | None = Header(default=None)) -> None:
    if x_budget_agent != "1":
        raise HTTPException(status_code=403, detail="missing client header")


class KeyIn(BaseModel):
    key: str = Field(min_length=10)
    remember: bool = False


class ChatIn(BaseModel):
    thread_id: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=8000)
    model: str | None = None


class ResumeIn(BaseModel):
    thread_id: str = Field(min_length=1, max_length=100)
    approved: bool
    edited: str | None = None


class UploadIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    content_b64: str


class ThreadIn(BaseModel):
    thread_id: str = Field(min_length=1, max_length=100)


app = FastAPI(title="Family Budget Manager", version=__version__)
protected = [Depends(require_client)]


@app.get("/api/info")
def info() -> dict[str, Any]:
    manifest = _manifest()
    spec = manifest.get("technical_specifications", {})
    return {
        "name": manifest.get("name", "Family Budget Manager"),
        "version": __version__,
        "default_model": manifest_default_model(),
        "models": spec.get("supported_models", [manifest_default_model()]),
        "has_key": bool(os.environ.get("OPENROUTER_API_KEY")),
        "langsmith": langsmith_status(),
        "workdir": str(Path.cwd()),
        "tools": [
            {"name": t.name, "description": (t.description or "").split("\n")[0]}
            for t in CHAT_TOOLS
        ],
        "features": spec.get("features_enabled", {}),
    }


@app.post("/api/key", dependencies=protected)
def set_key(body: KeyIn) -> dict[str, Any]:
    key = body.key.strip()
    os.environ["OPENROUTER_API_KEY"] = key
    if body.remember:  # stored only in the app's own folder, never sent anywhere else
        env = Path(".env")
        lines = [
            line
            for line in (env.read_text(encoding="utf-8").splitlines() if env.is_file() else [])
            if not line.startswith("OPENROUTER_API_KEY=")
        ]
        env.write_text("\n".join([*lines, f"OPENROUTER_API_KEY={key}"]) + "\n", encoding="utf-8")
    return {"has_key": True}


@app.post("/api/upload", dependencies=protected)
def upload(body: UploadIn) -> dict[str, str]:
    if not body.name.lower().endswith((".csv", ".pdf")):
        raise HTTPException(status_code=400, detail="אפשר להעלות קבצי CSV או PDF")
    try:
        raw = base64.b64decode(body.content_b64, validate=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="קובץ פגום") from exc
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="הקובץ גדול מדי (עד 5MB)")
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(body.name).suffix.lower()
    stem = safe_report_name(Path(body.name).stem, "upload").removesuffix(".md") + suffix
    path = UPLOADS_DIR / f"{uuid.uuid4().hex[:8]}_{stem}"
    path.write_bytes(raw)
    return {"path": str(path.resolve()), "name": body.name}


@app.post("/api/sample", dependencies=protected)
def sample() -> dict[str, str]:
    source = _resource_dir() / "samples" / "transactions_sample.csv"
    if not source.is_file():
        raise HTTPException(status_code=404, detail="קובץ הדוגמה לא נמצא")
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOADS_DIR / "transactions_sample.csv"
    shutil.copyfile(source, path)
    return {"path": str(path.resolve()), "name": path.name}


@app.post("/api/chat", dependencies=protected)
def chat(body: ChatIn) -> StreamingResponse:
    payload = {"messages": [("user", body.text)]}
    return StreamingResponse(
        run_stream(payload, body.thread_id, body.model), media_type="application/x-ndjson"
    )


@app.post("/api/resume", dependencies=protected)
def resume(body: ResumeIn) -> StreamingResponse:
    from langgraph.types import Command

    decision: dict[str, Any] = {"approved": body.approved}
    if body.edited and body.edited.strip():
        decision["edited"] = body.edited.strip()
    return StreamingResponse(
        run_stream(Command(resume=decision), body.thread_id), media_type="application/x-ndjson"
    )


@app.post("/api/summary", dependencies=protected)
def summary(body: ThreadIn) -> dict[str, str]:
    thread = _thread(body.thread_id)
    config = {"configurable": {"thread_id": body.thread_id, "model": thread.model}}
    state = graph().get_state(config)
    messages = list((state.values or {}).get("messages", []))
    if not messages:
        raise HTTPException(status_code=400, detail="אין עדיין שיחה לסכם")
    tracker = UsageTracker(thread.model)
    path = export_summary(
        messages,
        {"configurable": {"model": thread.model}, "callbacks": [tracker]},
        format_cost(thread.usage.totals()),
    )
    thread.usage.add(tracker)
    return {
        "path": str(path.resolve()),
        "filename": path.name,
        "text": path.read_text(encoding="utf-8"),
    }


WEB_DIR = _resource_dir() / "agent" / "web"
if (WEB_DIR / "index.html").is_file():
    app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")


# -- entry point ---------------------------------------------------------------------------


def data_dir() -> Path:
    """Where reports/, uploads/ and .env live. Packaged app: ~/Documents/Family Budget Manager."""
    configured = os.environ.get("BUDGET_AGENT_HOME")
    if configured:
        return Path(configured).expanduser()
    if getattr(sys, "frozen", False):
        return Path.home() / "Documents" / "Family Budget Manager"
    return Path.cwd()


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    parser = argparse.ArgumentParser(prog="budget-agent-server", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", DEFAULT_PORT)))
    parser.add_argument("--no-browser", action="store_true", help="do not open the UI")
    args = parser.parse_args(argv)

    for name in ("stdout", "stderr"):  # windowed builds have no console streams
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115
    home = data_dir()
    home.mkdir(parents=True, exist_ok=True)
    os.chdir(home)
    load_env()
    url = f"http://{args.host}:{args.port}/"
    print(f"Family Budget Manager {__version__} · {url} · data folder: {home}")
    if not args.no_browser:
        threading.Timer(1.2, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
