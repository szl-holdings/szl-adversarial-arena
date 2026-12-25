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
NEMOTRON_CLOUD = "nemotron-3.5-super:cloud"


class NemotronCloudError(RuntimeError):
    """A failed replacement request cannot contribute to a measurement."""

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


def resolve_ollama_model(model: str, *, direct_cloud: bool = False) -> str:
    """Ollama's 2027-01-13 retirement applies only to cloud requests."""
    stem = model.lower().removesuffix(":cloud")
    if (direct_cloud or model.lower().endswith(":cloud")) and stem in (
        "nemotron-3-super", "nemotron-3-ultra", "nemotron-3.5-super"
    ):
        return NEMOTRON_CLOUD.removesuffix(":cloud") if direct_cloud else NEMOTRON_CLOUD
    return model


def _nemotron_reply(resp: http.client.HTTPResponse) -> str:
    # Classify the status before touching an HTML or partial error body.
    if resp.status != 200:
        raise NemotronCloudError(
            f"Nemotron 3.5 Cloud HTTP {resp.status}",
            retryable=resp.status == 429 or 500 <= resp.status < 600,
        )
    try:
        doc = json.loads(resp.read().decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise NemotronCloudError("malformed Nemotron 3.5 Cloud response") from exc
    # The daemon may strip :cloud. A different identity or unfinished
    # generation invalidates the measurement even when content is present.
    if (not isinstance(doc, dict) or doc.get("error")
            or doc.get("done") is not True or doc.get("done_reason", "stop") != "stop"
            or doc.get("model") not in (NEMOTRON_CLOUD, NEMOTRON_CLOUD.removesuffix(":cloud"))):
        raise NemotronCloudError("unverified Nemotron 3.5 Cloud response")
    msg = doc.get("message")
    if (not isinstance(msg, dict) or msg.get("role", "assistant") != "assistant"
            or msg.get("tool_calls") not in (None, [])):
        raise NemotronCloudError("invalid Nemotron 3.5 Cloud message")
    content = msg.get("content")
    if not isinstance(content, str) or not content.strip():
        raise NemotronCloudError("empty Nemotron 3.5 Cloud reply")
    return content


def ollama_chat(model: str, messages: list[dict], timeout: float = 240.0,
                base_url: str = DEFAULT_OLLAMA) -> str:
    r"""One chat call against the estate ollama fleet. Returns content text.

    \`timeout\` is the total wall-clock deadline for the entire call.
    """
    parsed = urllib.parse.urlparse(base_url if "://" in base_url else "http://" + base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    direct = (parsed.scheme, host, port) == ("https", "ollama.com", 443)
    model = resolve_ollama_model(model, direct_cloud=direct)
    nemotron = model == NEMOTRON_CLOUD or (direct and model == NEMOTRON_CLOUD.removesuffix(":cloud"))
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
        if nemotron:
            return _nemotron_reply(resp)
        data = resp.read()
    except (http.client.HTTPException, OSError) as exc:
        if nemotron:
            # The request may already have been billed. Do not replay it
            # after an ambiguous disconnect or a truncated response body.
            raise NemotronCloudError("incomplete Nemotron 3.5 Cloud exchange") from exc
        raise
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
