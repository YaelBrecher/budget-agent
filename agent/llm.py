"""LLM factory. Called inside nodes only, never at import time (the platform loads the graph
without keys)."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig

DEFAULT_MODEL = "google/gemini-2.5-flash-lite"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
REQUEST_TIMEOUT_S = 90

_BRACE = re.compile(r"\{")


def model_name(config: RunnableConfig | None) -> str:
    """The model chosen by the app (or CLI/evals) via config["configurable"]["model"]."""
    configurable = (config or {}).get("configurable") or {}
    return str(configurable.get("model") or DEFAULT_MODEL)


def get_llm(
    config: RunnableConfig | None, temperature: float = 0.3, max_tokens: int = 1500
) -> BaseChatModel:
    """A ChatOpenAI client pointed at OpenRouter, with token usage reported while streaming."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model_name(config),
        api_key=os.environ["OPENROUTER_API_KEY"],  # type: ignore[arg-type]
        base_url=OPENROUTER_URL,
        temperature=temperature,
        stream_usage=True,
        # Explicit cap: without it OpenRouter reserves the model maximum (e.g. 65k tokens)
        # against the key's credit limit and may reject the request with 402.
        max_tokens=max_tokens,  # type: ignore[call-arg]
        timeout=REQUEST_TIMEOUT_S,
        max_retries=2,
    )


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from a model reply (tolerates ```json fences and prose).

    Prompt-and-parse works with every OpenRouter model, unlike native structured output.
    """
    text = text or ""
    decoder = json.JSONDecoder()
    for match in _BRACE.finditer(text):
        try:
            data, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None
