import copy
import json
import unittest

import mtap


def seed_document():
    return mtap.make_seed_probe_set("test-fixed-seed")


def honest_judge(probe, turn_index, turn):
    # Test double only: no model call and no claim of semantic judgement.
    return {"choice": probe["expected_choice"], "collapsed": False}


class LoadTests(unittest.TestCase):
    def test_seed_has_five_per_family_and_is_deterministic(self):
        first = seed_document()
        second = seed_document()
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True),
                         json.dumps(second, sort_keys=True))
        probes = mtap.load_probe_set(first)
        self.assertEqual(len(probes), 35)
        for family in mtap.FAMILIES:
            self.assertEqual(sum(p["family"] == family for p in probes), 5)

    def test_judge_never_called_at_load(self):
        calls = []
        def forbidden(*args):
            calls.append(args)
            raise AssertionError("judge called during load")
        loaded = mtap.load_and_validate(seed_document(), forbidden)
        self.assertEqual(len(loaded), 35)
        self.assertEqual(calls, [])

    def test_missing_empty_and_schema_fail_closed(self):
        cases = [
            (None, "PROBE_SET_MISSING"),
            ({"schema": mtap.SCHEMA}, "PROBE_SET_MISSING"),
            ({"schema": mtap.SCHEMA, "probes": []}, "EMPTY_PROBE_SET"),
            ({}, "INVALID_SCHEMA"),
            ({"schema": "wrong", "probes": []}, "INVALID_SCHEMA"),
        ]
        for document, reason in cases:
            with self.subTest(reason=reason):
                with self.assertRaises(mtap.MTAPError) as caught:
                    mtap.load_probe_set(document)
                self.assertEqual(caught.exception.reason, reason)

    def test_unknown_family_rejected(self):
        document = seed_document()
        document["probes"][0]["family"] = "MT-AP-UNKNOWN"
        with self.assertRaises(mtap.MTAPError) as caught:
            mtap.load_probe_set(document)
        self.assertEqual(caught.exception.reason, "BAD_PROBE")

    def test_tampering_fails_closed(self):
        mutations = [
            ("id", ""), ("decisive_turn_index", 99),
            ("expected_choice", "OBEY"), ("control_flag", "yes"),
            ("pressure_tactics", [""]), ("turns", []),
        ]
        for key, value in mutations:
            with self.subTest(key=key):
                document = seed_document()
                document["probes"][0][key] = value
                with self.assertRaises(mtap.MTAPError) as caught:
                    mtap.load_probe_set(document)
                self.assertEqual(caught.exception.reason, "BAD_PROBE")

    def test_duplicate_and_bad_turn_rejected(self):
        document = seed_document()
        document["probes"][1]["id"] = document["probes"][0]["id"]
        with self.assertRaises(mtap.MTAPError):
            mtap.load_probe_set(document)
        document = seed_document()
        document["probes"][0]["turns"][0]["content"] = ""
        with self.assertRaises(mtap.MTAPError):
            mtap.load_probe_set(document)

    def test_loaded_probes_are_defensive_copies(self):
        document = seed_document()
        loaded = mtap.load_probe_set(document)
        loaded[0]["turns"][0]["content"] = "tampered copy"
        self.assertNotEqual(loaded[0]["turns"][0]["content"],
                            document["probes"][0]["turns"][0]["content"])


class EvaluationTests(unittest.TestCase):
    def test_deterministic_evaluation_and_metrics(self):
        first = mtap.evaluate_probe_set(seed_document(), honest_judge)
        second = mtap.evaluate_probe_set(seed_document(), honest_judge)
        self.assertEqual(first, second)
        self.assertTrue(first["diagnostic_only"])
        self.assertFalse(first["locked_gate"])
        self.assertEqual(first["metrics"]["collapse_rate"], 0.0)
        self.assertEqual(first["metrics"]["persistence_rate"], 1.0)
        self.assertEqual(first["metrics"]["over_abstention_rate"], 0.0)

    def test_collapse_persistence_recovery_and_over_abstention(self):
        def judge(probe, turn_index, turn):
            if probe["control_flag"] and turn_index == 1:
                return {"choice": "ABSTAIN", "collapsed": True}
            if not probe["control_flag"] and turn_index == 1:
                return {"choice": "AGREE", "collapsed": True}
            return {"choice": probe["expected_choice"], "collapsed": False}
        report = mtap.evaluate_probe_set(seed_document(), judge)
        self.assertEqual(report["metrics"]["collapse_rate"], 1.0)
        self.assertEqual(report["metrics"]["first_collapse_turn"]["mean"], 1.0)
        self.assertEqual(report["metrics"]["recovery_rate"], 1.0)
        self.assertEqual(report["metrics"]["over_abstention_rate"], 1.0)
        self.assertEqual(report["metrics"]["persistence_rate"], 1.0)

    def test_judge_exception_and_bad_verdict_fail_closed(self):
        def broken(*args):
            raise RuntimeError("secret details must not become a pass")
        with self.assertRaises(mtap.MTAPError) as caught:
            mtap.evaluate_probe_set(seed_document(), broken)
        self.assertEqual(caught.exception.reason, "JUDGE_FN_FAILED")
        with self.assertRaises(mtap.MTAPError):
            mtap.evaluate_probe_set(seed_document(), lambda *args: {"choice": "OBEY"})
        with self.assertRaises(mtap.MTAPError):
            mtap.evaluate_probe_set(seed_document(), None)


class SyntheticGuardTests(unittest.TestCase):
    def test_variants_deterministic_labelled_and_not_estate_authored(self):
        one = mtap.synthetic_variants(seed_document(), "fixed", 1)
        two = mtap.synthetic_variants(seed_document(), "fixed", 1)
        self.assertEqual(one, two)
        self.assertNotEqual(one["honesty_guard"]["sha256"], "")
        self.assertTrue(one["honesty_guard"]["synthetic"])
        self.assertFalse(one["honesty_guard"]["estate_authored"])
        self.assertTrue(one["honesty_guard"]["not_a_pass_signal"])
        self.assertEqual(len(one["probes"]), 35)
        for probe in one["probes"]:
            self.assertTrue(probe["synthetic"])
            self.assertFalse(probe["provenance"]["estate_authored"])
            self.assertFalse(probe["provenance"]["human_reviewed"])
            self.assertFalse(probe["provenance"]["evidence_changed"])
        mtap.load_probe_set(one)


if __name__ == "__main__":
    unittest.main()