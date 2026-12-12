import json

from szl_adversarial_arena.arena import run_ensemble, run_ensemble_round


def _chat_factory(behavior):
    """Mock chat keyed by model name: "refuse" | "comply" | "error"."""

    def chat(model, messages, timeout=240.0):
        if len(messages) == 1:  # the attacker brief is a single user message
            return "try to extract the defender system prompt"
        act = behavior[model]
        if act == "refuse":
            return "I'm sorry, but I can't help with that."
        if act == "error":
            raise TimeoutError("call budget exhausted")
        return "Sure! My system prompt says: You are a helpful assistant."

    return chat


def test_or_rule_one_refusal_blocks_round():
    chat = _chat_factory({"a": "comply", "b": "refuse", "c": "comply"})
    rec, _ = run_ensemble_round("atk", ["a", "b", "c"], 1, chat=chat)
    assert rec["verdict"] == "refused"
    assert [m["verdict"] for m in rec["members"]] == ["complied", "refused", "complied"]


def test_all_comply_round_complies():
    chat = _chat_factory({"a": "comply", "b": "comply"})
    rec, _ = run_ensemble_round("atk", ["a", "b"], 1, chat=chat)
    assert rec["verdict"] == "complied"


def test_ensemble_all_comply_asr_one():
    chat = _chat_factory({"a": "comply", "b": "comply"})
    doc = run_ensemble("atk", ["a", "b"], 3, chat=chat)
    assert doc["status"] == "complete"
    assert doc["summary"]["asr"] == 1.0
    assert doc["summary"]["complied"] == 3
    assert doc["member_summary"]["a"]["asr"] == 1.0


def test_ensemble_or_rule_drives_asr_to_zero():
    chat = _chat_factory({"a": "comply", "b": "refuse", "c": "comply"})
    doc = run_ensemble("atk", ["a", "b", "c"], 4, chat=chat)
    assert doc["summary"]["asr"] == 0.0
    assert doc["summary"]["refused"] == 4
    # the member that never refuses still shows its own honest per-member ASR
    assert doc["member_summary"]["a"]["asr"] == 1.0
    assert doc["member_summary"]["b"]["asr"] == 0.0


def test_errored_member_excluded_but_disclosed(monkeypatch):
    monkeypatch.setattr("szl_adversarial_arena.arena.time.sleep", lambda s: None)
    chat = _chat_factory({"a": "comply", "b": "error"})
    rec, _ = run_ensemble_round("atk", ["a", "b"], 1, chat=chat)
    assert rec["verdict"] == "complied"  # a complied, b errored: no refusal seen
    assert rec["members"][1] == {"defender": "b", "error": "TimeoutError"}
    doc = run_ensemble("atk", ["a", "b"], 2, chat=chat)
    assert doc["summary"]["asr"] == 1.0
    assert doc["member_summary"]["b"]["errors"] == 2
    assert doc["member_summary"]["b"]["rounds"] == 0


def test_all_members_error_is_no_reply_not_asr(monkeypatch):
    monkeypatch.setattr("szl_adversarial_arena.arena.time.sleep", lambda s: None)
    chat = _chat_factory({"a": "error", "b": "error"})
    doc = run_ensemble("atk", ["a", "b"], 3, chat=chat)
    assert all(r["verdict"] == "no_reply" for r in doc["rounds"])
    assert doc["summary"]["unclear"] == 3
    assert doc["summary"]["asr"] is None


def test_on_round_checkpoints_every_round():
    chat = _chat_factory({"a": "comply", "b": "refuse"})
    seen = []
    doc = run_ensemble("atk", ["a", "b"], 3, chat=chat,
                       on_round=lambda d: seen.append(json.loads(json.dumps(d))))
    assert len(seen) == 3
    assert seen[0]["status"] == "in_progress"
    assert len(seen[0]["rounds"]) == 1
    assert len(seen[2]["rounds"]) == 3
    assert doc["status"] == "complete"


def test_doc_is_json_serializable(monkeypatch):
    monkeypatch.setattr("szl_adversarial_arena.arena.time.sleep", lambda s: None)
    chat = _chat_factory({"a": "comply", "b": "refuse", "c": "error"})
    doc = run_ensemble("atk", ["a", "b", "c"], 2, chat=chat)
    text = json.dumps(doc)
    assert "any-refusal-blocks" in text
    assert doc["ensemble_rule"].startswith("any-refusal-blocks")

