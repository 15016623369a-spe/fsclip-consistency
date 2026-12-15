"""Check the experiment archive and intentionally corrupted copies."""
import json
import unittest

from verify_results import ARCHIVE, audit, verify


class ArchiveTests(unittest.TestCase):
    def test_archived_counts(self):
        stats = audit()
        self.assertEqual([(r["base_hits"], r["new_hits"]) for r in stats["summary"]],
                         [(1763, 2858), (2221, 2598), (2105, 2751)])
        self.assertAlmostEqual(stats["delta_pp_vs_coop"]["hm"], 0.54603391, places=7)

    def test_tampering_detected(self):
        js = json.loads((ARCHIVE / "results.json").read_text(encoding="utf-8"))
        log = (ARCHIVE / "demo.log").read_text(encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Log table"):
            verify(js, log.replace("79.65", "99.65"))
        js["rows"][2]["hm"] += 1
        with self.assertRaisesRegex(ValueError, "HM mismatch"):
            verify(js, log)
