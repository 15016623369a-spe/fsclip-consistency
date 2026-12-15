"""Compare replayed predictions to the archived hit counts and test integrity checks."""
from pathlib import Path
import tempfile
import unittest

from analyze_pairs import analyze
from verify_results import ARCHIVE, audit


class PairedTests(unittest.TestCase):
    def test_official_replay(self):
        replay = analyze(ARCHIVE / "paired.csv", repeats=100)
        for name in ("base", "new"):
            group = replay[name]
            self.assertEqual(group["hits"], [r[name + "_hits"] for r in audit()["summary"]])
            self.assertEqual(group["corrected"] - group["lost"], group["hits"][2] - group["hits"][1])

    def test_duplicate_row_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            lines = (ARCHIVE / "paired.csv").read_text(encoding="utf-8").splitlines()
            lines[-1] = lines[1]
            path = Path(d) / "duplicate.csv"
            path.write_text("\n".join(lines), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                analyze(path)
