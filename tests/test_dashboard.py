import importlib.util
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
    repo_dash = os.path.join(os.path.dirname(__file__), "..", "dashboard", "index.html")
    if os.path.exists(repo_dash):
        assert open(repo_dash, encoding="utf-8").read() == first
