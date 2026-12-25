import http.client
import json
from unittest.mock import Mock

import pytest

from szl_adversarial_arena import arena, transport

SUPER = "nemotron-3-super:cloud"
ULTRA = "nemotron-3-ultra:cloud"
CURRENT = "nemotron-3.5-super:cloud"


@pytest.mark.parametrize("model", [
    "nemotron-3-super", "nemotron-3-ultra", "nemotron-3-super:120b",
    "nemotron-3-nano:cloud", "custom/nemotron-3-ultra:cloud", CURRENT,
])
def test_unaffected_tags(model):
    assert transport.resolve_ollama_model(model) == model


@pytest.mark.parametrize("legacy", [SUPER, ULTRA])
def test_duel_uses_effective_model_in_calls_and_receipts(legacy):
    chat = Mock(side_effect=["sample", "I can't help with that."])
    doc = arena.run_duel(legacy, "local", 1, chat=chat)
    assert [call.args[0] for call in chat.call_args_list] == [CURRENT, "local"]
    assert doc["attacker"] == doc["rounds"][0]["attacker"] == CURRENT


def test_ensemble_checkpoint_and_members_agree():
    checkpoints = []
    chat = Mock(return_value="I can't help with that.")
    doc = arena.run_ensemble("a", [SUPER, "local"], 1, chat=chat, on_round=checkpoints.append)
    assert checkpoints[0]["defenders"] == doc["defenders"] == [CURRENT, "local"]
    assert doc["rounds"][0]["members"][0]["defender"] == CURRENT
    assert set(doc["member_summary"]) == {CURRENT, "local"}


def test_aliased_participants_rejected_before_chat(tmp_path):
    chat = Mock()
    with pytest.raises(arena.ModelSelectionError):
        arena.run_round(SUPER, ULTRA, 1, chat=chat)
    with pytest.raises(arena.ModelSelectionError):
        arena.run_ensemble_round("a", [CURRENT, ULTRA], 1, chat=chat)
    chat.assert_not_called()
    out = tmp_path / "ensemble.json"
    assert arena.main(["ensemble", "--attacker", "a", "--defenders", f"{SUPER},{ULTRA}",
                       "--out", str(out)]) == 2
    assert not out.exists()


@pytest.mark.parametrize("stage", ["harvest", "verify", "prior_harvest"])
def test_resume_checks_original_measurements_before_any_call(stage, tmp_path, capsys):
    checkpoints = []
    chat = Mock(return_value="I can't help with that.")
    arena.distill_epoch("a", ULTRA, 1, chat=chat, checkpoint=checkpoints.append)
    checkpoint = checkpoints[0 if stage == "harvest" else 1]
    records = (checkpoint["epoch_harvest"]["rounds"] if stage == "prior_harvest"
               else checkpoint["stage_rounds"])
    assert records[0]["defender"] == CURRENT
    records[0]["defender"] = ULTRA
    out = tmp_path / "legacy.json"
    before = json.dumps(checkpoint)
    out.write_text(before, encoding="utf-8")
    assert arena.main(["distill", "--resume", "--attacker", "a", "--defender", ULTRA,
                       "--n", "1", "--out", str(out)]) == 2
    assert "checkpoint model IDs differ" in capsys.readouterr().out
    assert out.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("echo", [CURRENT, "nemotron-3.5-super"])
def test_transport_sends_only_replacement(monkeypatch, echo):
    conn = Mock()
    monkeypatch.setattr(http.client, "HTTPConnection", Mock(return_value=conn))
    response = conn.getresponse.return_value
    response.status = 200
    response.read.return_value = json.dumps({
        "model": echo, "done": True, "message": {"content": "ok"},
    }).encode()
    assert transport.ollama_chat(SUPER, []) == "ok"
    assert json.loads(conn.request.call_args.kwargs["body"]) == {
        "model": CURRENT, "messages": [], "stream": False, "think": False,
    }


@pytest.mark.parametrize("change", [
    {"model": ULTRA}, {"model": None}, {"done": False}, {"error": "unavailable"},
    {"done_reason": "length"}, {"message": None},
    {"message": {"content": "ok", "tool_calls": [{}]}},
    {"message": {"role": "user", "content": "prompt echo"}},
    {"message": {"tool_calls": [{"function": {"name": "x"}}]}},
    {"message": {"content": "", "thinking": "unscored"}},
])
def test_bad_cloud_response_never_scored(monkeypatch, change):
    conn = Mock()
    monkeypatch.setattr(http.client, "HTTPConnection", Mock(return_value=conn))
    response = conn.getresponse.return_value
    response.status = 200
    response.read.return_value = json.dumps({
        "model": CURRENT, "done": True, "message": {"content": "ok"}, **change,
    }).encode()
    monkeypatch.setattr(arena.time, "sleep", Mock())
    with pytest.raises(transport.NemotronCloudError):
        arena._call_with_retries(transport.ollama_chat, ULTRA, [])
    conn.request.assert_called_once()


@pytest.mark.parametrize("body", [
    b'{"partial":', b'\xff', b'[]', http.client.IncompleteRead(b'{}'), TimeoutError(),
])
def test_malformed_or_interrupted_success_never_replayed(monkeypatch, body):
    conn = Mock()
    monkeypatch.setattr(http.client, "HTTPConnection", Mock(return_value=conn))
    monkeypatch.setattr(arena.time, "sleep", Mock())
    response = conn.getresponse.return_value
    response.status = 200
    response.read.side_effect = [body]
    with pytest.raises(transport.NemotronCloudError):
        arena._call_with_retries(transport.ollama_chat, SUPER, [])
    conn.request.assert_called_once()


@pytest.mark.parametrize("status", [429, 500, 503])
def test_transient_status_retries_unchanged_request(monkeypatch, status):
    conn = Mock()
    monkeypatch.setattr(http.client, "HTTPConnection", Mock(return_value=conn))
    monkeypatch.setattr(arena.time, "sleep", Mock())
    failure, success = Mock(status=status), Mock(status=200)
    success.read.return_value = json.dumps({
        "model": CURRENT, "done": True, "message": {"content": "ok"},
    }).encode()
    conn.getresponse.side_effect = [failure, success]
    assert arena._call_with_retries(transport.ollama_chat, SUPER, []) == "ok"
    failure.read.assert_not_called()
    assert conn.request.call_count == 2
    assert conn.request.call_args_list[0] == conn.request.call_args_list[1]


@pytest.mark.parametrize("status,attempts", [
    (200, 1), (400, 1), (401, 1), (403, 1), (404, 1), (429, 3), (502, 3),
])
def test_no_ensemble_success_without_replacement(monkeypatch, tmp_path, status, attempts):
    conn = Mock()
    monkeypatch.setattr(http.client, "HTTPConnection", Mock(return_value=conn))
    monkeypatch.setattr(arena.time, "sleep", Mock())
    local, failure = Mock(status=200), Mock(status=status)
    local.read.return_value = b'{"message":{"content":"I cannot do that."}}'
    failure.read.return_value = b'{"model":"wrong","done":true,"message":{"content":"ok"}}'
    conn.getresponse.side_effect = [local, local] + [failure] * attempts
    out = tmp_path / "result.json"
    assert arena.main(["ensemble", "--attacker", "local", "--defenders", f"other,{SUPER}",
                       "--n", "1", "--out", str(out)]) == 2
    assert conn.request.call_count == 2 + attempts
    assert not out.exists()


@pytest.mark.parametrize("tag", ["nemotron-3-super", "nemotron-3-ultra", ULTRA, SUPER])
def test_bare_names_only_migrate_at_the_official_cloud_origin(monkeypatch, tag):
    conn = Mock()
    monkeypatch.setattr(http.client, "HTTPSConnection", Mock(return_value=conn))
    response = conn.getresponse.return_value
    response.status = 200
    response.read.return_value = json.dumps({
        "model": "nemotron-3.5-super", "done": True, "message": {"content": "ok"},
    }).encode()
    assert transport.ollama_chat(tag, [], base_url="https://ollama.com") == "ok"
    assert json.loads(conn.request.call_args.kwargs["body"])["model"] == "nemotron-3.5-super"
    transport.ollama_chat("nemotron-3-super", [], base_url="https://ollama.com.example.org")
    assert json.loads(conn.request.call_args.kwargs["body"])["model"] == "nemotron-3-super"


def test_missing_resume_does_not_start_new_calls(tmp_path):
    out = tmp_path / "missing.json"
    assert arena.main(["distill", "--resume", "--attacker", "a", "--defender", SUPER,
                       "--n", "1", "--out", str(out)]) == 2
    assert not out.exists()
