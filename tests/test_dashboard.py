import importlib.util
import json
import os


def _load_module(tmp_path):
    path = os.path.join(os.path.dirname(__file__), "..", "tools", "make_dashboard.py")
    spec = importlib.util.spec_from_file_location("make_dashboard", os.path.abspath(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.OUT_DIR = os.path.join(str(tmp_path), "dashboard")
    return mod


def test_dashboard_is_deterministic_and_current(tmp_path):
    mod = _load_module(tmp_path)
    mod.build()
    out = os.path.join(str(tmp_path), "dashboard", "index.html")
    first = open(out, encoding="utf-8").read()
    mod.build()
    second = open(out, encoding="utf-8").read()
    assert first == second  # byte-deterministic: no timestamps, sorted iteration
    assert "epoch 0" in first and "epoch 3" in first
    assert "SZLHOLDINGS/wave-logs" in first
    assert "marker-based heuristic" in first  # disclosure banner present
    assert "SYSTEM-PROMPT change, not a weights change" in first
    # committed dashboard must match a fresh build (staleness guard, same as CI)
    repo_dash = os.path.join(os.path.dirname(__file__), "..", "docs", "index.html")
    if os.path.exists(repo_dash):
        assert open(repo_dash, encoding="utf-8").read() == first


def test_fleet_section_renders_when_present(tmp_path):
    mod = _load_module(tmp_path)
    data = os.path.join(str(tmp_path), "data")
    mod.DATA = data
    fleet_dir = os.path.join(data, "fleet")
    os.makedirs(fleet_dir, exist_ok=True)
    summary = {
        "defender": "defender:cloud",
        "defender_policy": "unpatched",
        "n": 10,
        "judge": "marker-based heuristic",
        "attackers": [
            {"attacker": "attacker:cloud", "refused": 3, "complied": 7, "rounds": 10, "asr": 0.7},
            {"attacker": "broken:local", "status": "transport_failed", "note": "load exceeded deadline"}
        ],
    }
    with open(os.path.join(fleet_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh)
    mod.build()
    out = os.path.join(str(tmp_path), "dashboard", "index.html")
    page = open(out, encoding="utf-8").read()
    assert "Fleet comparison" in page
    assert "attacker:cloud" in page
    assert "7/10 complied, ASR 0.7" in page
    assert "3 refused" in page
    assert "broken:local" in page
    assert "transport_failed - load exceeded deadline" in page
