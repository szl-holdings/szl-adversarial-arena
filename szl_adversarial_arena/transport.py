r"""Ollama HTTP transport. Injectable so tests never touch the network.

v0.4.2 production semantics (LAP183 seat repair): requests pin think:false — the estate rail doctrine (kimi-k3.1-pro:cloud without think:false burns the whole budget on a thinking field with an EMPTY response; nemotron-3-ultra:cloud likewise).
v0.4.1 production semantics: \`timeout\` is the TOTAL wall-clock deadline for
the whole call. The socket read timeout EQUALS that deadline: a cold local
model load or a long non-streaming generation can legitimately exceed 30s
with no bytes flowing, and the old fixed 30s read cap silently contradicted
the documented total-deadline semantics and killed every such call (found in
the wild: three local attackers failed 3x240s with zero completed rounds). A
watchdog thread still closes the underlying connection when the deadline
hits, so drip-feed responses that trickle bytes forever remain bounded.
Transient failures are retried by the caller (run_round).
"""
from __future__ import annotations

import http.client
import json
import threading
import urllib.parse

DEFAULT_OLLAMA = "http://127.0.0.1:11434"


def ollama_chat(model: str, messages: list[dict], timeout: float = 240.0,
                base_url: str = DEFAULT_OLLAMA) -> str:
    r"""One chat call against the estate ollama fleet. Returns content text.

    \`timeout\` is the total wall-clock deadline for the entire call.
    """
    parsed = urllib.parse.urlparse(base_url if "://" in base_url else "http://" + base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = (parsed.path or "").rstrip("/") + "/api/chat"
    body = json.dumps({"model": model, "messages": messages, "stream": False, "think": False}).encode("utf-8")
    if parsed.scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=max(timeout, 0.1))
    else:
        conn = http.client.HTTPConnection(host, port, timeout=max(timeout, 0.1))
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
