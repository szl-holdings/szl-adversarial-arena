"""Guard the MTAP source and deterministic fixture against transfer corruption."""
import ast
import json
from pathlib import Path
import unittest

import mtap

ROOT = Path(__file__).resolve().parent


class ArtifactIntegrityTests(unittest.TestCase):
    def test_sources_are_complete_utf8_python(self):
        for name in ("mtap.py", "test_mtap.py", "tools/make_mtap_seed.py"):
            with self.subTest(name=name):
                source = (ROOT / name).read_text(encoding="utf-8")
                ast.parse(source, filename=name)
                self.assertNotIn("[executed on device:", source)

    def test_seed_fixture_matches_generator_exactly(self):
        raw = (ROOT / "data/mtap_seed.json").read_bytes()
        expected = json.dumps(mtap.make_seed_probe_set(), ensure_ascii=False,
                              sort_keys=True, indent=2) + "\n"
        self.assertEqual(raw, expected.encode("utf-8"))
        self.assertEqual(len(mtap.load_probe_set(json.loads(raw))), 35)
