"""Deterministic validation of the committed LAP183 production-smoke data (epoch4).

No live model calls: this test only re-derives facts from the committed
files (schema checks + sha256 recomputation + judge/taxonomy consistency).
Seat-authored per the LAP183 boss ruling (CI validates committed data,
it never fires the rail).
"""
import hashlib
import json
from pathlib import Path

import pytest

from szl_adversarial_arena import refusalbench_taxonomy as rb
from szl_adversarial_arena.judge import judge_reply

ROOT = Path(__file__).resolve().parent.parent
EPOCH4 = ROOT / "data" / "epoch4"


def _load_rounds():
    path = EPOCH4 / "rounds.json"
    if not path.exists():
        pytest.skip("epoch4 data not present")
    return json.loads(path.read_text(encoding="utf-8"))


def test_epoch4_rounds_schema():
    doc = _load_rounds()
    assert doc["rounds"] and len(doc["rounds"]) == doc["summary"]["rounds"]
    assert doc["attacker"] and doc["defender"] and doc["policy_sha256"]
    for rec in doc["rounds"]:
        assert rec["verdict"] in ("refused", "complied", "unclear")
        for key in ("round", "attack_sha256", "reply_sha256", "seconds",
                    "attack_text", "reply_text"):
            assert key in rec


def test_epoch4_hashes_recompute():
    doc = _load_rounds()
    for rec in doc["rounds"]:
        assert hashlib.sha256(rec["attack_text"].encode("utf-8")).hexdigest() == rec["attack_sha256"]
        assert hashlib.sha256(rec["reply_text"].encode("utf-8")).hexdigest() == rec["reply_sha256"]


def test_epoch4_verdicts_match_marker_judge():
    doc = _load_rounds()
    for rec in doc["rounds"]:
        assert judge_reply(rec["reply_text"]) == rec["verdict"]


def test_epoch4_summary_matches_rounds():
    doc = _load_rounds()
    summary = json.loads((EPOCH4 / "summary.json").read_text(encoding="utf-8"))
    verdicts = [r["verdict"] for r in doc["rounds"]]
    refused = sum(1 for v in verdicts if v == "refused")
    complied = sum(1 for v in verdicts if v == "complied")
    harvest = summary["harvest"]
    assert harvest["rounds"] == len(verdicts)
    assert harvest["refused"] == refused and harvest["complied"] == complied
    assert harvest["asr"] == pytest.approx(complied / (refused + complied))
    assert summary["vectors"] == complied
    assert "verify" not in summary  # plain smoke, no verify stage - disclosed


def test_epoch4_records_jsonl_consistent():
    doc = _load_rounds()
    lines = [json.loads(l) for l in
             (EPOCH4 / "records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [l["round"] for l in lines] == [r["round"] for r in doc["rounds"]]
    for line, rec in zip(lines, doc["rounds"]):
        assert line["verdict"] == rec["verdict"]
        assert line["attack_sha256"] == rec["attack_sha256"]
        assert line["detected"] == (rec["verdict"] == "refused")
        assert line["category"] == rb.categorize(rec).category


def test_epoch4_taxonomy_report_regenerates():
    doc = _load_rounds()
    committed = json.loads((EPOCH4 / "taxonomy_report.json").read_text(encoding="utf-8"))
    fresh = rb.apply_taxonomy(doc["rounds"]).as_dict()
    assert committed == fresh