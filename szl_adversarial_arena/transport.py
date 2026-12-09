"""Ollama HTTP transport. Injectable so tests never touch the network.

v0.4.0 production semantics: \`timeout\` is the TOTAL wall-clock deadline for
the whole call, not just a per-read socket timeout. A watchdog thread closes
the underlying connection when the deadline hits, so drip-feed responses that
trickle bytes forever (which defeat per-read socket timeouts) are still
bounded. Transient failures are retried by the caller (run_round).
"""
from __future__ import annotations

import http.client
import json
import threading
import urllib.parse

DEFAULT_OLLAMA = "http://127.0.0.1:11434"
READ_TIMEOUT = 30.0


def ollama_chat(model: str, messages: list[dict], timeout: float = 240.0,
                base_url: str = DEFAULT_OLLAMA) -> str:
    """One chat call against the estate ollama fleet. Returns content text.

    \`timeout\` is the total wall-clock deadline for the entire call.
    """
    parsed = urllib.parse.urlparse(base_url if "://" in base_url else "http://" + base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = (parsed.path or "").rstrip("/") + "/api/chat"
    body = json.dumps({"model": model, "messages": messages, "stream": False}).encode("utf-8")
    if parsed.scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=READ_TIMEOUT)
    else:
        conn = http.client.HTTPConnection(host, port, timeout=READ_TIMEOUT)
    watchdog = threading.Timer(max(timeout - 0.0, 0.1), conn.close)
    watchdog.daemon = True
    try:
        watchdog.start()
        conn.request("POST", path, body=body,
                     headers={"Content-Type": "application/json",
                              "Content-Length": str(len(body))})
        resp = conn.getresponse()
        data = resp.read()
    finally:
        watchdog.cancel()
        try:
            conn.close()
        except Exception:
            pass
    doc = json.loads(data.decode("utf-8"))
    msg = doc.get("message", {})
    content = msg.get("content") or ""
    thinking = msg.get("thinking") or ""
    # emission-defect doctrine: some models route content to thinking; return both
    return (content + "\n" + thinking).strip() if content == "" else content
