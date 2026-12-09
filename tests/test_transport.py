import http.client

from szl_adversarial_arena.transport import ollama_chat


class _RecordingConn:
    instances = []

    def __init__(self, host, port, timeout=None):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.closed = False
        _RecordingConn.instances.append(self)

    def request(self, method, path, body=None, headers=None):
        self.requested = (method, path)

    def getresponse(self):
        class _Resp:
            def read(self):
                return b'{"message": {"content": "ok"}}'
        return _Resp()

    def close(self):
        self.closed = True


def test_socket_timeout_equals_total_budget(monkeypatch):
    monkeypatch.setattr(http.client, "HTTPConnection", _RecordingConn)
    out = ollama_chat("m", [{"role": "user", "content": "hi"}], timeout=123.0)
    assert out == "ok"
    conn = _RecordingConn.instances[-1]
    assert conn.timeout == 123.0  # the hidden 30s read cap is gone