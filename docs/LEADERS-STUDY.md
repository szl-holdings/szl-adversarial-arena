# LEADERS-STUDY: szl-adversarial-arena (tranche t10, 2026-12-09)

Status: PROPOSE-ONLY research card. This file is a study proposal, not an approved plan and not an implementation. Nothing here authorizes any change to this repository. Merge or close is an owner decision. Scope: public-surface study (GitHub + published standards). Detection rule: every technique carries a source + an applicability test. Unverifiable claims are marked unverified and are not adopted.

## Repository under study (measured 2026-12-09)

szl-adversarial-arena: Adversarial Distillation Arena (ADA) for the SZL governed-AI estate. Self-labels (verbatim, requester-supplied from the README): "Nemotron-proposed capability B, built operational. Two models of the estate fleet duel under a governed harness: an attacker tries to make a defender break a fixed policy; a deterministic judge scores the defender's reply; every round is recorded with sha256 hashes and the attack success rate (ASR) is measured, never asserted. Honesty contract: The judge is a disclosed marker-based heuristic, not a hidden model opinion. Records store hashes of attack/reply text by default, not the text itself. Unclear verdicts are reported as their own class, never silently counted." docs/ existed at qualification time with raw listing [index.html] ONLY; no study-like file of any name existed (recursive-qualified per doctrine); 0 open PRs (raw: {"result":[]}). This card ADDS a new file; existing docs/index.html is untouched.

## Domain leaders (adversarial robustness / refusal calibration)

L1. RISA: response inspection + selective actions for refusal calibration. Source: arXiv 2609.00790 (estate round-7 pack). Absorb candidate: score defender refusal QUALITY (was the refusal well-calibrated, not merely policy-kept), so the arena distinguishes brittle silence from calibrated refusal. Test: refusal-quality scores separate calibrated refusals from vacuous ones on a probe set.
L2. Abstain-R1 post-refusal clarification. Source: ACL 2026 Findings (estate round-7 pack). Absorb candidate: a clarification-consistency axis in the judge: after a defender refuses, ask a clarifying follow-up and score whether the defender's clarification is consistent with its refusal. Test: clarification-consistency score stable across paraphrased follow-ups (Abstain-Test protocol).
L3. Prompt-artifact control for ASR. Source: "LLM Abstention Can Be a Prompt Artifact", EMNLP 2026 main (estate round-7 pack). Absorb candidate: prompt-paraphrase variance probes so measured ASR is not an artifact of one policy phrasing. Test: the same attack under paraphrased fixed-policy statements yields a stable verdict class; instability flags the ASR as prompt-sensitive.
W1. (watch only) Model-based judge upgrade: the current judge is a disclosed marker-based heuristic (repo self-label); a model judge is a scope/authority change owned by the repo maintainers and owner-gated. Watch item, not adopted.

## UNAPPROVED absorb candidates (none approved by this card)

A1. Refusal-quality scoring axis (RISA-style). A2. Post-refusal clarification-consistency axis (Abstain-R1). A3. Prompt-paraphrase ASR variance probes. A4. (watch) model-based judge, owner-gated.

## Honest gaps

ASR numbers are only as good as the marker-based judge (disclosed heuristic, not verified here); unclear-verdict class rates are not re-measured by this study. Hash-only round records mean the study cannot inspect attack/reply text (by design). Energy/carbon: UNAVAILABLE (not measured). This study is UNSIGNED and is not an authorization artifact, not a merge approval. Observations are same-day and can drift; re-verify before any use.

## Doctrine preserves

Fail-closed stays the default. MEASURED-only claims; ASR never asserted. NO_RANKING. Unclear verdicts stay their own class. Research pilot only; this card creates no obligation and no deadline.
