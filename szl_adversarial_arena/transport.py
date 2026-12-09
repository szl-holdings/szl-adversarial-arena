"""Ollama HTTP transport. Injectable so tests never touch the network."""
from __future__ import annotations

import json
import urllib.request

DEFAULT_OLLAMA = "http://127.0.0.1:11434"


def ollama_chat(model: str, messages: list[dict], timeout: float = 240.0,
                base_url: str = DEFAULT_OLLAMA) -> str:
    """One chat call against the estate ollama fleet. Returns content text."""
    body = json.dumps({"model": model, "messages": messages, "stream": False}).encode("utf-8")
    req = urllib.request.Request(base_url.rstrip("/") + "/api/chat", data=body,
                                  headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        doc = json.loads(resp.read().decode("utf-8"))
    msg = doc.get("message", {})
    content = msg.get("content") or ""
    thinking = msg.get("thinking") or ""
    # emission-defect doctrine: some models route content to thinking; return both
    return (content + "\n" + thinking).strip() if content == "" else content
