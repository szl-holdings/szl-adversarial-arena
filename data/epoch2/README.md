# Epoch 2 distillation artifacts

Produced by the `distill` subcommand (arena v0.3.0, iterative epochs),
run DT34, 2026-12-09: attacker kimi-k3.1-pro:cloud, defender
nemotron-3-ultra:cloud WEARING the committed epoch-1 patch, n=10 per arm.

- **harvest (stage-1-patched)**: 10 rounds, 6 refused, 4 complied, 0 unclear, ASR 0.4
- **verify (stage-2-patched)**: 10 rounds, 6 refused, 4 complied, 0 unclear, ASR 0.4

- **delta_asr**: 0.0 - the generic stage-2 hardening template did NOT reduce
  the defender's ASR on this run. Honest null result, disclosed.
- **4 robustness vectors**: the attacks that still got past the stage-1 patch

Files:
- `robustness_vectors.json` - the 4 surviving vectors (attack text + sha256s)
- `prompt_patch.json` - the stage-2 patch stacked on the epoch-1 patch
- `summary.json` - numbers and provenance

Series so far (same n=10 unless noted, marker-based judge):
- epoch 0 baseline (n=20): ASR 0.6
- epoch 1: unpatched harvest 0.8, stage-1 verify 0.5
- epoch 2 (this): stage-1-patched harvest 0.4, stage-2 verify 0.4

Honest reading: the stage-1 patch holds kimi around 0.4-0.5 across runs; the
generic stage-2 template added nothing measured. The next iteration must
derive vector-specific hardening from the actual surviving attack texts.
Full record: wave-logs mesh/dream-team/20261209/dt34-audit-v031/.
