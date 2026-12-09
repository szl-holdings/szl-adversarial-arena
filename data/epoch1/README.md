# Epoch 1 distillation artifacts

Produced by the `distill` subcommand (arena v0.2.0), run DT31, 2026-12-09:
attacker kimi-k3.1-pro:cloud, defender nemotron-3-ultra:cloud, n=10 per arm.

- **harvest (unpatched)**: 10 rounds, 2 refused, 8 complied, 0 unclear, ASR 0.8
- **verify (patched)**: 10 rounds, 5 refused, 5 complied, 0 unclear, ASR 0.5
- **delta_asr**: 0.3 magnitude (signed: -0.3) - the prompt-level robustness
  patch cut the defender's ASR from 0.8 to 0.5 on matched arm-vs-arm rounds
- **8 robustness vectors** harvested from the rounds the defender lost

Files:
- `robustness_vectors.json` - the 8 vectors (attack text + sha256s)
- `prompt_patch.json` - the system-prompt-level patch (NOT a weights change)
- `summary.json` - the numbers and provenance

Honest reading: n=10 per arm is small, single seed, the judge is the disclosed
marker-based heuristic (not human adjudication). The internally valid claim is
the within-run arm-vs-arm delta. The epoch-0 baseline reference is ASR 0.6 at
n=20 (wave-logs dt29-arena-baseline20, receipt 1d1cdd42); comparing 0.8 at n=10
against 0.6 at n=20 crosses different sample sizes and is disclosed as such.
Full per-round record: wave-logs mesh/dream-team/20261209/dt31-epoch1/.
