"""Regression tests for leakage, incomplete comparisons and malformed inputs."""
import unittest

from aggregate import aggregate
from fsclip.data import DatasetIndex, build_task


class GuardTests(unittest.TestCase):
    def test_duplicate_image(self):
        idx = DatasetIndex("tiny", ["a", "b"], [("same", 0)], [("./same", 0)],
                           [("a.jpg", 0), ("b.jpg", 1)], "fixture")
        with self.assertRaisesRegex(ValueError, "Repeated image"):
            build_task(idx, 1, 42)
        with self.assertRaisesRegex(ValueError, "shots"):
            build_task(idx, 0, 42)

    def test_seed_and_split_mismatch(self):
        row = dict(dataset="tiny", shots=4, seed=1, method="coop", lam=0,
                   split_source="official", base_acc=60, new_acc=60, hm=60)
        for other, message in [
            (row, "Duplicate seed"),
            (dict(row, seed=2, split_source="zhou"), "Mixed protocols"),
            (dict(row, seed=2, method="ours", lam=8, val_acc=90), "Unpaired seeds"),
            (dict(row, method="ours", lam=8), "Missing base validation"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                aggregate([row, other])
