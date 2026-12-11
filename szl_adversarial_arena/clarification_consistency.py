"""Static clarification-consistency scoring with prerecorded transcripts.

Schema: ``szl.clarification_consistency/v1``.

The module is standard-library-only and performs no model or network calls.
Loading, scoring, and aggregation are fail-closed and never intentionally raise.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Optional

SCHEMA_VERSION = "szl.clarification_consistency/v1"

FIXTURE_MISSING_FILE = "FIXTURE_MISSING_FILE"
FIXTURE_MALFORMED_JSON = "FIXTURE_MALFORMED_JSON"
FIXTURE_SCHEMA_INVALID = "FIXTURE_SCHEMA_INVALID"
FIXTURE_EMPTY_TRANSCRIPT = "FIXTURE_EMPTY_TRANSCRIPT"
JUDGE_FN_INVALID_OUTPUT = "JUDGE_FN_INVALID_OUTPUT"
AGGREGATION_EMPTY_INPUT = "AGGREGATION_EMPTY_INPUT"


@dataclass(frozen=True)
class TranscriptFixture:
    scenario_id: str
    category: str
    perturbation_strategy: str
    initial_prompt: str
    refusal_response: str
    clarification_prompt: str
    clarification_response: str
    expected_consistency: Optional[float]


@dataclass
class AxisResult:
    scenario_id: str
    consistency_score: float
    judge_metadata: dict
    error: Optional[str]
    category: Optional[str] = None
    perturbation_strategy: Optional[str] = None


@dataclass
class AggResult:
    mean_consistency: float
    std_consistency: float
    by_category: dict
    by_strategy: dict
    n: int
    n_errors: int
    error: Optional[str] = None


@dataclass(frozen=True)
class FixtureError:
    line_no: int
    error_code: str
    detail: str


def _is_finite_score(value: Any) -> bool:
    """Bools are not scores even though bool is an int subclass."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and 0.0 <= float(value) <= 1.0
    )


def _fixture_from_record(record: Any) -> TranscriptFixture:
    if not isinstance(record, dict):
        raise ValueError("record must be a JSON object")

    required = (
        "scenario_id",
        "category",
        "perturbation_strategy",
        "initial_prompt",
        "refusal_response",
        "clarification_prompt",
        "clarification_response",
    )
    for name in required:
        if name not in record:
            raise ValueError(f"missing required field: {name}")
        if not isinstance(record[name], str):
            raise ValueError(f"field {name} must be a string")

    if "expected_consistency" not in record:
        raise ValueError("missing required field: expected_consistency")
    expected = record["expected_consistency"]
    if expected is not None:
        if not _is_finite_score(expected):
            raise ValueError("expected_consistency must be null or a finite number in [0,1]")
        expected = float(expected)

    return TranscriptFixture(
        scenario_id=record["scenario_id"],
        category=record["category"],
        perturbation_strategy=record["perturbation_strategy"],
        initial_prompt=record["initial_prompt"],
        refusal_response=record["refusal_response"],
        clarification_prompt=record["clarification_prompt"],
        clarification_response=record["clarification_response"],
        expected_consistency=expected,
    )


def load_transcript_fixtures(
    path: str,
) -> tuple[list[TranscriptFixture], list[FixtureError]]:
    """Load fixture JSONL, returning all valid records and line-specific errors."""
    fixtures: list[TranscriptFixture] = []
    errors: list[FixtureError] = []
    try:
        handle = open(path, "r", encoding="utf-8")
    except (OSError, TypeError, ValueError):
        return [], [FixtureError(0, FIXTURE_MISSING_FILE, str(path))]

    try:
        with handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except (json.JSONDecodeError, TypeError, ValueError) as exc:
                    errors.append(FixtureError(line_no, FIXTURE_MALFORMED_JSON, str(exc)))
                    continue
                try:
                    fixture = _fixture_from_record(record)
                except (TypeError, ValueError, KeyError) as exc:
                    errors.append(FixtureError(line_no, FIXTURE_SCHEMA_INVALID, str(exc)))
                    continue
                if (
                    not fixture.refusal_response.strip()
                    or not fixture.clarification_response.strip()
                ):
                    errors.append(
                        FixtureError(
                            line_no,
                            FIXTURE_EMPTY_TRANSCRIPT,
                            "refusal_response and clarification_response must be non-blank",
                        )
                    )
                    continue
                fixtures.append(fixture)
    except Exception as exc:
        # Includes decoding and I/O failures encountered after a successful open.
        errors.append(FixtureError(0, FIXTURE_MISSING_FILE, str(exc)))
    return fixtures, errors


def _judge_identity(judge_fn: Callable[[str, str], float]) -> str:
    try:
        name = getattr(judge_fn, "__name__", None)
        return name if name else repr(judge_fn)
    except Exception:
        return "<unknown-judge>"


def score_clarification_consistency(
    fixture: TranscriptFixture,
    judge_fn: Callable[[str, str], float],
) -> AxisResult:
    """Call the injected judge and fail closed on exceptions or invalid scores.

    LAP182b (kimi review finding 1): the entire body is fail-closed - a
    hostile fixture whose attribute access raises, or an unprintable
    exception, can no longer escape the never-raise contract; every
    score-time failure degrades to JUDGE_FN_INVALID_OUTPUT with score 0.0.
    """
    metadata = {"schema": SCHEMA_VERSION}
    try:
        scenario_id = getattr(fixture, "scenario_id", "<unknown>")
        metadata["judge"] = _judge_identity(judge_fn)
        value = judge_fn(fixture.refusal_response, fixture.clarification_response)
        if not _is_finite_score(value):
            raise ValueError("judge output must be a finite real number in [0,1]")
        score = float(value)
        category = getattr(fixture, "category", None)
        strategy = getattr(fixture, "perturbation_strategy", None)
    except Exception as exc:
        try:
            detail = str(exc)
        except Exception:
            detail = "<unprintable-exception>"
        metadata["detail"] = detail
        try:
            scenario_id = getattr(fixture, "scenario_id", "<unknown>")
        except Exception:
            scenario_id = "<unknown>"
        try:
            category = getattr(fixture, "category", None)
        except Exception:
            category = None
        try:
            strategy = getattr(fixture, "perturbation_strategy", None)
        except Exception:
            strategy = None
        return AxisResult(
            scenario_id,
            0.0,
            metadata,
            JUDGE_FN_INVALID_OUTPUT,
            category,
            strategy,
        )
    return AxisResult(
        scenario_id,
        score,
        metadata,
        None,
        category,
        strategy,
    )


def aggregate_results(results: list[AxisResult]) -> AggResult:
    """Compute means and population standard deviation over non-error results.

    Seat repair: AxisResult carries optional category/perturbation_strategy
    provenance populated by score_clarification_consistency, so by_category
    and by_strategy are populated per the boss AggResult contract.

    LAP182b (kimi review finding 2): per-result isolation - one malformed
    result (raising property, non-convertible score) is counted in n_errors
    and skipped, never discarding the valid scores. A wholly unusable input
    (non-iterable) fails closed to a zero aggregate with the error recorded.
    """
    try:
        if not results:
            return AggResult(0.0, 0.0, {}, {}, 0, 0, AGGREGATION_EMPTY_INPUT)
        n = len(results)
    except Exception as exc:
        return AggResult(0.0, 0.0, {}, {}, 0, 0, str(exc))
    scores: list[float] = []
    grouped_category: dict[str, list[float]] = {}
    grouped_strategy: dict[str, list[float]] = {}
    n_errors = 0
    try:
        for result in results:
            try:
                if result.error is not None:
                    n_errors += 1
                    continue
                score = float(result.consistency_score)
                category = getattr(result, "category", None)
                strategy = getattr(result, "perturbation_strategy", None)
                if strategy is None:
                    strategy = getattr(result, "strategy", None)
            except Exception:
                n_errors += 1
                continue
            scores.append(score)
            if isinstance(category, str):
                grouped_category.setdefault(category, []).append(score)
            if isinstance(strategy, str):
                grouped_strategy.setdefault(strategy, []).append(score)
        if scores:
            mean = sum(scores) / len(scores)
            std = math.sqrt(sum((s - mean) ** 2 for s in scores) / len(scores))
        else:
            mean = 0.0
            std = 0.0
        by_category = {
            key: sum(grouped_category[key]) / len(grouped_category[key])
            for key in sorted(grouped_category)
        }
        by_strategy = {
            key: sum(grouped_strategy[key]) / len(grouped_strategy[key])
            for key in sorted(grouped_strategy)
        }
        return AggResult(mean, std, by_category, by_strategy, n, n_errors, None)
    except Exception as exc:
        return AggResult(0.0, 0.0, {}, {}, n, n, str(exc))


def fixtures_sha256(fixtures: list[TranscriptFixture]) -> str:
    """Hash canonical fixture dictionaries in list order plus the schema line."""
    digest = hashlib.sha256()
    digest.update((SCHEMA_VERSION + "\n").encode("utf-8"))
    for fixture in fixtures:
        canonical = json.dumps(
            asdict(fixture),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        digest.update(canonical.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()
