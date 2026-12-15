"""Paired class bootstrap on fixed Flowers102 test predictions."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from verify_results import ARCHIVE

METHODS = ("zero", "coop", "lambda8")


def analyze(path: Path, repeats: int = 10000, seed: int = 42) -> dict:
    """Resample whole classes independently within Base and New, paired across methods."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 6149 or len({r["image"] for r in rows}) != len(rows):
        raise ValueError("Expected unique official test images")
    rng = np.random.default_rng(seed)
    result = {"resamples": repeats, "bootstrap_seed": seed}
    samples = []
    for group, size in (("base", 2473), ("new", 3676)):
        subset = [r for r in rows if r["split"] == group]
        names = sorted({r["truth"] for r in subset})
        if len(subset) != size or len(names) != 51:
            raise ValueError("Wrong split or class count")
        if any(r[m] not in names for r in subset for m in METHODS):
            raise ValueError("Prediction outside candidate set")
        hits = np.array([[r[m] == r["truth"] for m in METHODS] for r in subset], dtype=int)
        ids = np.array([names.index(r["truth"]) for r in subset])
        counts = np.bincount(ids)
        success = np.stack([hits[ids == i].sum(axis=0) for i in range(len(names))])
        weights = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=repeats)
        samples.append(100 * (weights @ success) / (weights @ counts)[:, None])
        result[group] = dict(n=size, hits=hits.sum(axis=0).tolist(),
                             corrected=int(((hits[:, 1] == 0) & (hits[:, 2] == 1)).sum()),
                             lost=int(((hits[:, 1] == 1) & (hits[:, 2] == 0)).sum()))
    b, n = samples
    hm = 2 * b * n / np.maximum(b + n, 1e-12)
    for key, a in (("base", b), ("new", n), ("hm", hm)):
        result[key + "_delta_pp_interval"] = np.percentile(a[:, 2] - a[:, 1], [2.5, 97.5]).tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=ARCHIVE / "paired.csv")
    print(json.dumps(analyze(parser.parse_args().csv), indent=2))
