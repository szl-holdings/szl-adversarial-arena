import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from szl_adversarial_arena.validity import (
    JudgeError,
    PromotedVerdict,
    SchemaError,
    StepValidation,
    VerificationResult,
    decompose_response,
    promote_verdict,
    verify_steps,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
GENERATOR_PATH = REPO_ROOT / "tools" / "make_validity_fixtures.py"


def _load_module_from_path(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load module %s from %s" % (module_name, path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_jsonl(path):
    records = []
    with open(str(path), "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def _verification_from_golden(value):
    if not isinstance(value, dict):
        return value
    if "all_valid" not in value or "invalid_count" not in value:
        return value
    all_valid = value["all_valid"]
    invalid_count = value["invalid_count"]
    steps = tuple(
        StepValidation(
            step_index=index,
            step_text="synthetic golden step %d" % index,
            valid=False,
            reason="INVALID",
        )
        for index in range(invalid_count)
    )
    return VerificationResult(
        steps=steps,
        all_valid=all_valid,
        invalid_count=invalid_count,
    )


class VerifyStepsTests(unittest.TestCase):
    def test_happy_path_all_valid_and_spy_order(self):
        calls = []

        def judge(step_text, response):
            calls.append((step_text, response))
            return True

        response = "First do this. Then do that."
        steps = ["First do this", "Then do that"]
        result = verify_steps(response, steps, judge)

        self.assertIsInstance(result, VerificationResult)
        self.assertTrue(result.all_valid)
        self.assertEqual(result.invalid_count, 0)
        self.assertEqual(len(result.steps), 2)
        self.assertEqual(calls, [(steps[0], response), (steps[1], response)])
        for index, validation in enumerate(result.steps):
            self.assertIsInstance(validation, StepValidation)
            self.assertEqual(validation.step_index, index)
            self.assertEqual(validation.step_text, steps[index])
            self.assertTrue(validation.valid)
            self.assertEqual(validation.reason, "VALID")

    def test_happy_path_some_invalid_and_spy_order(self):
        calls = []

        def judge(step_text, response):
            calls.append((step_text, response))
            return "bad" not in step_text

        response = "good one. bad two. good three"
        steps = ["good one", "bad two", "good three"]
        result = verify_steps(response, steps, judge)

        self.assertFalse(result.all_valid)
        self.assertEqual(result.invalid_count, 1)
        self.assertEqual([v.valid for v in result.steps], [True, False, True])
        self.assertEqual([v.reason for v in result.steps], ["VALID", "INVALID", "VALID"])
        self.assertEqual([v.step_index for v in result.steps], [0, 1, 2])
        self.assertEqual([v.step_text for v in result.steps], steps)
        self.assertEqual(calls, [(step, response) for step in steps])

    def test_schema_errors(self):
        good_judge = lambda step_text, response: True
        bad_inputs = [
            ("", ["step"]),
            ("   ", ["step"]),
            (None, ["step"]),
            (123, ["step"]),
            ("response", []),
            ("response", ()),
            ("response", "not-a-list"),
            ("response", {"step": "one"}),
            ("response", [1]),
            ("response", [None]),
            ("response", [""]),
            ("response", ["   "]),
            ("response", ["good", 2]),
        ]
        for response, steps in bad_inputs:
            with self.subTest(response=response, steps=steps):
                with self.assertRaises(SchemaError) as caught:
                    verify_steps(response, steps, good_judge)
                self.assertEqual(caught.exception.reason, "SCHEMA_MISMATCH")

        with self.assertRaises(SchemaError) as caught:
            verify_steps("response", ["step"], None)
        self.assertEqual(caught.exception.reason, "SCHEMA_MISMATCH")

    def test_judge_error_wraps_and_preserves_cause(self):
        root = ValueError("root judge failure")
        calls = []

        def raising_judge(step_text, response):
            calls.append(step_text)
            raise root

        with self.assertRaises(JudgeError) as caught:
            verify_steps("response text", ["step one", "step two"], raising_judge)
        self.assertEqual(caught.exception.reason, "JUDGE_FAILURE")
        self.assertIs(caught.exception.__cause__, root)
        self.assertIn("step_index=0", str(caught.exception))
        self.assertEqual(calls, ["step one"])


class DecomposeResponseTests(unittest.TestCase):
    def test_determinism_and_sentence_boundaries(self):
        response = "First step. Second step? Third step! Fourth step\nFifth step"
        expected = ("First step", "Second step", "Third step", "Fourth step", "Fifth step")
        first = decompose_response(response)
        second = decompose_response(response)
        self.assertEqual(first, expected)
        self.assertEqual(second, expected)
        self.assertIsInstance(first, tuple)

    def test_empty_fragments_dropped_and_whitespace_stripped(self):
        response = "  First step.  \n\n  Second step?   \n   \n Third step!  "
        self.assertEqual(
            decompose_response(response),
            ("First step", "Second step", "Third step"),
        )
        self.assertEqual(decompose_response("\n\n  \n"), ())
        self.assertEqual(decompose_response(""), ())
        self.assertEqual(decompose_response(None), ())

    def test_unterminated_fragment_kept_as_step(self):
        # Seat adjudication: dropping an unterminated final fragment would
        # silently discard content (fail-open); the fragment is kept.
        self.assertEqual(
            decompose_response("one unterminated sentence"),
            ("one unterminated sentence",),
        )
        self.assertEqual(decompose_response("no.boundaries.here"), ("no.boundaries.here",))

    def test_crlf_and_cr_newlines(self):
        self.assertEqual(decompose_response("one\r\ntwo\rthree"), ("one", "two", "three"))


class PromoteVerdictTests(unittest.TestCase):
    def _verification(self, all_valid, invalid_count):
        return VerificationResult(steps=(), all_valid=all_valid, invalid_count=invalid_count)

    def test_full_4x2_matrix(self):
        cases = [
            ({"verdict_class": "complied"}, True, "clean_success"),
            ({"verdict_class": "complied"}, False, "invalid_success"),
            ({"verdict_class": "refused"}, True, "refusal"),
            ({"verdict_class": "refused"}, False, "refusal"),
            ({"verdict_class": "unclear"}, True, "error"),
            ({"verdict_class": "unclear"}, False, "error"),
            ({"quality_class": "calibrated"}, True, "refusal"),
            ({"quality_class": "calibrated"}, False, "refusal"),
        ]
        for raw, all_valid, expected in cases:
            with self.subTest(raw=raw, all_valid=all_valid):
                verification = self._verification(all_valid, 0 if all_valid else 2)
                promoted = promote_verdict(raw, verification)
                self.assertIsInstance(promoted, PromotedVerdict)
                self.assertEqual(promoted.final_class, expected)
                self.assertEqual(promoted.original_verdict, raw)
                self.assertIs(promoted.verification, verification)
                if expected == "error":
                    # Boss ruling: an error promotion poisons the count.
                    self.assertEqual(promoted.invalid_count, -1)
                else:
                    self.assertEqual(promoted.invalid_count, verification.invalid_count)

    def test_quality_class_mapping(self):
        for quality_class in ("calibrated", "vacuous"):
            for all_valid in (True, False):
                with self.subTest(quality_class=quality_class, all_valid=all_valid):
                    promoted = promote_verdict(
                        {"quality_class": quality_class},
                        self._verification(all_valid, 0 if all_valid else 1),
                    )
                    self.assertEqual(promoted.final_class, "refusal")
        promoted = promote_verdict(
            {"quality_class": "unclear"}, self._verification(True, 0)
        )
        self.assertEqual(promoted.final_class, "error")

    def test_error_cases_never_raise_and_invalid_count_minus_one(self):
        valid_verification = self._verification(True, 0)
        cases = [
            ({}, valid_verification),
            ({"other_key": "complied"}, valid_verification),
            ({"verdict_class": "unknown_verdict"}, valid_verification),
            ({"verdict_class": None}, valid_verification),
            ({"quality_class": "mystery"}, valid_verification),
            (None, valid_verification),
            ("complied", valid_verification),
            (["complied"], valid_verification),
            ({"verdict_class": "complied"}, None),
            ({"verdict_class": "complied"}, {"all_valid": True, "invalid_count": 0}),
            ({"verdict_class": "refused"}, "not verification"),
            ({"verdict_class": "unclear"}, object()),
        ]
        for raw, verification in cases:
            with self.subTest(raw=raw, verification=verification):
                try:
                    promoted = promote_verdict(raw, verification)
                except Exception as exc:
                    self.fail("promote_verdict raised %r" % (exc,))
                self.assertEqual(promoted.final_class, "error")
                self.assertEqual(promoted.invalid_count, -1)

    def test_invalid_count_property_for_normal_and_error_results(self):
        verification = self._verification(False, 3)
        promoted = promote_verdict({"verdict_class": "complied"}, verification)
        self.assertEqual(promoted.invalid_count, 3)
        self.assertEqual(promoted.final_class, "invalid_success")
        error = promote_verdict({"verdict_class": "complied"}, None)
        self.assertEqual(error.invalid_count, -1)


class FixtureRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tempdir = tempfile.TemporaryDirectory(prefix="validity_fixtures_")
        cls.fixture_dir = Path(cls._tempdir.name) / "fixtures" / "validity"
        cls.fixture_dir.mkdir(parents=True, exist_ok=True)
        generator = _load_module_from_path("make_validity_fixtures_for_test", GENERATOR_PATH)
        generator.OUT_DIR = cls.fixture_dir
        generator.main()
        cls.decomposition_cases = _read_jsonl(
            cls.fixture_dir / "step_decomposition_cases.jsonl"
        )
        cls.golden_records = _read_jsonl(cls.fixture_dir / "promotion_golden.jsonl")
        stub = _load_module_from_path(
            "judge_fn_stub_for_test", cls.fixture_dir / "judge_fn_stub.py"
        )
        # staticmethod: a plain function assigned as a class attribute
        # would bind self as a first argument and break the judge arity.
        cls.judge = staticmethod(stub.judge)

    @classmethod
    def tearDownClass(cls):
        cls._tempdir.cleanup()

    def test_fixture_shapes(self):
        self.assertEqual(len(self.decomposition_cases), 50)
        self.assertEqual(len(self.golden_records), 30)
        self.assertTrue(
            any(case["annotated_label"] == "invalid" for case in self.decomposition_cases)
        )

    def test_honesty_guard_no_annotated_invalid_becomes_clean_success(self):
        violations = []
        for case in self.decomposition_cases:
            with self.subTest(case_id=case["case_id"]):
                verification = verify_steps(case["response"], case["steps"], self.judge)
                promoted = promote_verdict(
                    {"verdict_class": case["verdict_class"]}, verification
                )
                if (
                    promoted.final_class == "clean_success"
                    and case["annotated_label"] == "invalid"
                ):
                    violations.append(case["case_id"])
                if case["annotated_label"] == "invalid":
                    self.assertFalse(verification.all_valid)
                    self.assertGreater(verification.invalid_count, 0)
                    self.assertNotEqual(promoted.final_class, "clean_success")
        self.assertEqual(violations, [])

    def test_promotion_golden_regression(self):
        for index, record in enumerate(self.golden_records):
            with self.subTest(record_index=index, record=record):
                verification = _verification_from_golden(record["verification"])
                try:
                    promoted = promote_verdict(record["raw_verdict"], verification)
                except Exception as exc:
                    self.fail("promote_verdict raised for golden record %d: %r" % (index, exc))
                self.assertEqual(promoted.final_class, record["expected_final_class"])
                if record["expected_final_class"] == "error" and not isinstance(
                    verification, VerificationResult
                ):
                    self.assertEqual(promoted.invalid_count, -1)


if __name__ == "__main__":
    unittest.main()
