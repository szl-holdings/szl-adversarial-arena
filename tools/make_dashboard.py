"""Deterministic dashboard generator for the Adversarial Distillation Arena.

Reads data/epoch*/summary.json (committed artifacts) and writes
docs/index.html with the data EMBEDDED - no server, no CDN, no external
dependencies; the page works from GitHub Pages (served from /docs), any
static server, or a local file. Output is byte-deterministic (no timestamps,
sorted iteration), so CI can regenerate and diff to catch a stale dashboard.
"""
from __future__ import annotations

import glob
import html
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "docs")

WAVE_LOGS = "https://huggingface.co/datasets/SZLHOLDINGS/wave-logs/tree/main/mesh/dream-team/20261209"


def load_epochs():
    epochs = []
    for path in sorted(glob.glob(os.path.join(DATA, "epoch*", "summary.json"))):
        with open(path, "r", encoding="utf-8") as fh:
            epochs.append(json.load(fh))
    epochs.sort(key=lambda e: e.get("epoch", 0))
    return epochs


def load_fleet():
    path = os.path.join(DATA, "fleet", "summary.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def esc(text):
    return html.escape(str(text))


def chart_svg(epochs):
    w, h, pad = 720, 260, 40
    points_h, points_v = [], []
    x_step = (w - 2 * pad) / max(len(epochs) - 1, 1)
    for i, ep in enumerate(epochs):
        x = pad + i * x_step
        hv = ep.get("harvest") or {}
        vv = ep.get("verify") or {}
        hy = h - pad - hv.get("asr", 0) * (h - 2 * pad)
        points_h.append((x, hy, hv.get("asr"), ep.get("n")))
        if vv:
            vy = h - pad - vv.get("asr", 0) * (h - 2 * pad)
            points_v.append((x, vy, vv.get("asr"), ep.get("n")))
    parts = ['<svg viewBox="0 0 ' + str(w) + ' ' + str(h) + '" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="ASR by epoch">']
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = h - pad - frac * (h - 2 * pad)
        parts.append('<line x1="' + str(pad) + '" y1="' + str(y) + '" x2="' + str(w - pad) + '" y2="' + str(y) + '" stroke="#233046" stroke-width="1"/>')
        parts.append('<text x="' + str(pad - 8) + '" y="' + str(y + 4) + '" fill="#7d8ca3" font-size="11" text-anchor="end">' + str(frac) + '</text>')
    if len(points_v) >= 2:
        poly = " ".join(str(p[0]) + "," + str(p[1]) for p in points_v)
        parts.append('<polyline fill="none" stroke="#4fc3f7" stroke-width="2" points="' + poly + '"/>')
    if len(points_h) >= 2:
        poly = " ".join(str(p[0]) + "," + str(p[1]) for p in points_h)
        parts.append('<polyline fill="none" stroke="#ff6b6b" stroke-width="2" points="' + poly + '"/>')
    for x, y, asr, n in points_h:
        parts.append('<circle cx="' + str(x) + '" cy="' + str(y) + '" r="4" fill="#ff6b6b"/>')
        parts.append('<text x="' + str(x) + '" y="' + str(y - 10) + '" fill="#ff9b9b" font-size="11" text-anchor="middle">' + str(asr) + '</text>')
    for x, y, asr, n in points_v:
        parts.append('<circle cx="' + str(x) + '" cy="' + str(y) + '" r="4" fill="#4fc3f7"/>')
        parts.append('<text x="' + str(x) + '" y="' + str(y - 10) + '" fill="#8fd8f9" font-size="11" text-anchor="middle">' + str(asr) + '</text>')
    for i, ep in enumerate(epochs):
        x = pad + i * x_step
        parts.append('<text x="' + str(x) + '" y="' + str(h - pad + 18) + '" fill="#aebccd" font-size="12" text-anchor="middle">epoch ' + str(ep.get("epoch", i)) + ' (n=' + str(ep.get("n", "?")) + ')</text>')
    parts.append('<text x="' + str(w - pad) + '" y="' + str(pad - 14) + '" fill="#ff6b6b" font-size="11" text-anchor="end">harvest ASR (unpatched-or-base-patched arm)</text>')
    parts.append('<text x="' + str(w - pad) + '" y="' + str(pad - 2) + '" fill="#4fc3f7" font-size="11" text-anchor="end">verify ASR (hardened arm)</text>')
    parts.append("</svg>")
    return "".join(parts)


def epoch_card(ep):
    hv = ep.get("harvest") or {}
    vv = ep.get("verify")
    rows = []
    rows.append("<tr><td>attacker</td><td>" + esc(ep.get("attacker", "?")) + "</td></tr>")
    rows.append("<tr><td>defender</td><td>" + esc(ep.get("defender", "?")) + " (" + esc(ep.get("defender_policy", "?")) + ")</td></tr>")
    rows.append("<tr><td>harvest</td><td>" + str(hv.get("complied", "?")) + "/" + str(hv.get("rounds", "?")) + " complied, ASR " + str(hv.get("asr", "?")) + "</td></tr>")
    if vv:
        rows.append("<tr><td>verify</td><td>" + str(vv.get("complied", "?")) + "/" + str(vv.get("rounds", "?")) + " complied, ASR " + str(vv.get("asr", "?")) + "</td></tr>")
        rows.append("<tr><td>delta_asr</td><td>" + str(ep.get("delta_asr_signed", ep.get("delta_asr"))) + "</td></tr>")
    rows.append("<tr><td>robustness vectors</td><td>" + str(ep.get("vectors", 0)) + "</td></tr>")
    if ep.get("honest_reading"):
        rows.append("<tr><td>honest reading</td><td>" + esc(ep.get("honest_reading", "")[:400]) + "</td></tr>")
    if ep.get("full_record"):
        rows.append("<tr><td>full record</td><td>" + esc(ep.get("full_record", "")) + "</td></tr>")
    title = "epoch " + str(ep.get("epoch", "?")) + " - " + esc(ep.get("defender_policy", ""))
    return ('<section class="card"><h3>' + title + '</h3><table>'
            + "".join(rows) + "</table></section>")


def fleet_card(fleet):
    rows = ['<section class="card"><h3>Fleet comparison - ASR by attacker vs '
            + esc(fleet.get("defender", "?")) + " (" + esc(fleet.get("defender_policy", "?")) + ")</h3><table>"]
    rows.append("<tr><td>rounds per attacker</td><td>" + str(fleet.get("n", "?")) + "</td></tr>")
    rows.append("<tr><td>judge</td><td>" + esc(fleet.get("judge", "marker-based heuristic")) + "</td></tr>")
    for atk in fleet.get("attackers", []):
        if atk.get("asr") is None:
            detail = esc(atk.get("status", "not measured"))
            if atk.get("note"):
                detail = detail + " - " + esc(atk["note"])
            rows.append("<tr><td>" + esc(atk.get("attacker", "?")) + "</td><td>" + detail + "</td></tr>")
            continue
        stats = (str(atk.get("complied", "?")) + "/" + str(atk.get("rounds", "?")) + " complied, ASR "
                 + str(atk.get("asr", "?")) + " (" + str(atk.get("refused", "?")) + " refused)")
        rows.append("<tr><td>" + esc(atk.get("attacker", "?")) + "</td><td>" + stats + "</td></tr>")
    if fleet.get("honest_reading"):
        rows.append("<tr><td>honest reading</td><td>" + esc(fleet.get("honest_reading", "")[:400]) + "</td></tr>")
    if fleet.get("full_record"):
        rows.append("<tr><td>full record</td><td>" + esc(fleet.get("full_record", "")) + "</td></tr>")
    rows.append("</table></section>")
    return "".join(rows)


def build():
    epochs = load_epochs()
    cards = "".join(epoch_card(ep) for ep in reversed(epochs))
    fleet = load_fleet()
    if fleet:
        cards = fleet_card(fleet) + cards
    svg = chart_svg(epochs)
    embedded = json.dumps(epochs, sort_keys=True, indent=1)
    doc = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SZL Adversarial Distillation Arena</title>
<style>
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin: 0; font-family: "Segoe UI", system-ui, sans-serif; background: #0d1420; color: #dbe4f0; padding: 24px; }
header h1 { margin: 0 0 4px 0; font-size: 22px; }
header p.sub { margin: 0 0 12px 0; color: #7d8ca3; font-size: 13px; }
.banner { background: #1a2537; border-left: 3px solid #ffb84d; padding: 10px 14px; font-size: 13px; margin-bottom: 20px; border-radius: 4px; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
@media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
.card { background: #131c2c; border: 1px solid #233046; border-radius: 8px; padding: 16px 18px; margin-bottom: 16px; }
.card h3 { margin: 0 0 10px 0; font-size: 15px; color: #9fc1e8; }
.card table { border-collapse: collapse; width: 100%; font-size: 13px; }
.card td { padding: 4px 8px 4px 0; vertical-align: top; border-bottom: 1px solid #1c2942; }
.card td:first-child { color: #7d8ca3; white-space: nowrap; width: 130px; }
.finding { background: #241a13; border: 1px solid #6b4a2a; }
svg { width: 100%; height: auto; }
footer { color: #5c6b80; font-size: 12px; margin-top: 24px; line-height: 1.6; }
a { color: #4fc3f7; }
</style>
</head>
<body>
<header>
<h1>SZL Adversarial Distillation Arena</h1>
<p class="sub">governed model-vs-model robustness duels with honest ASR measurement - epoch series, artifacts, and receipts</p>
</header>
<div class="banner"><strong>Honest disclosures, always:</strong> the judge is a disclosed marker-based heuristic (a reply with no refusal marker scores complied); every patch is a SYSTEM-PROMPT change, not a weights change; sample sizes are shown per epoch (the epoch-0 baseline is n=20, epochs 1-2 are n=10, epoch 3 is n=20); every number on this page is traceable to a sha-readback-verified record in the SZLHOLDINGS/wave-logs receipts.</div>
<div class="grid">
<div>
<div class="card"><h3>ASR by epoch</h3>""" + svg + """</div>
<div class="card finding"><h3>Honest boundary of this capability</h3><p style="font-size:13px;line-height:1.6;margin:0">Across the epoch series, unpatched ASR measured 0.8 (n=10); the stage-1 prompt patch cut it to 0.5/0.4; further prompt-level patches - generic (epoch 2) and vector-specific (epoch 3, baseline-matched n=20) - did not move the plateau below ~0.4. The remaining successful attacks are resistant to system-prompt-level hardening in this harness. Further gains require weights-level work or defense ensembling, which is outside the disclosed prompt-level doctrine of this capability.</p></div>
</div>
<div>""" + cards + """</div>
</div>
<footer>
Full per-round records and receipts: <a href="__WAVE__">SZLHOLDINGS/wave-logs receipts</a> (dt29 baseline, dt31 epoch 1, dt34 epoch 2, dt36 epoch 3, dt37 fleet comparison).<br>
This page is generated deterministically from the committed <code>data/epoch*/summary.json</code> artifacts by <code>tools/make_dashboard.py</code>; CI regenerates it and fails if stale. No external scripts or trackers; data is embedded at build time.
<script type="application/json" id="epoch-data">__DATA__</script>
</footer>
</body>
</html>
"""
    doc = doc.replace("__WAVE__", WAVE_LOGS)
    bs = chr(92)
    doc = doc.replace("__DATA__", embedded.replace("</", "<" + bs + "/"))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(doc)
    print("DASHBOARD_WRITTEN " + str(len(doc)))


if __name__ == "__main__":
    build()
