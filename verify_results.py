"""Offline audit of the archived demo. Uses only Python's standard library."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parent / "evidence" / "flowers102"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify(report: dict, log: str) -> dict:
    """Recompute harmonic means, infer hit counts, and cross-check the log."""
    config = {"dataset": "flowers102", "shots": 4, "seed": 1, "epochs": 30,
              "split_source": "oxford_official", "n_test_base": 2473, "n_test_new": 3676}
    for key, expected in config.items():
        require(report[key] == expected, f"Unexpected {key}")
    for key in ("dataset", "seed", "epochs", "shots"):
        require(report["args"][key] == report[key], f"Conflicting {key}")
    require(report["args"]["backbone"] == "ViT-B/16" and report["args"]["n_views"] == 8
            and report["args"]["lam"] == 8, "Wrong backbone, views or lambda")
    require("train(base) 204 | val(base) 204 | test base 2473 / new 3676" in log,
            "Task count mismatch")
    rows = report["rows"]
    require([r["lam"] for r in rows] == [None, 0, 8], "Expected three ordered baselines")
    names = ["Zero-shot CLIP", "CoOp (λ=0)", "Ours (λ=8)"]
    summary = []
    for name, r in zip(names, rows):
        require(r["method"] == name, "Method mismatch")
        hits = []
        for group in ("base", "new"):
            accuracy = r[group + "_acc"]
            total = report["n_test_" + group]
            require(0 <= accuracy <= 100, "Invalid accuracy")
            count = round(accuracy * total / 100)
            require(abs(100 * count / total - accuracy) < 1e-8, "Noninteger hit count")
            hits.append(count)
        b, n = r["base_acc"], r["new_acc"]
        hm = 2 * b * n / (b + n) if b + n else 0.0
        require(math.isclose(r["hm"], hm, abs_tol=1e-9, rel_tol=0), "HM mismatch")
        line = f"{name:<16}{b:8.2f}{n:8.2f}{hm:8.2f}{r['train_time_s']:10.1f}"
        require(line in log, "Log table mismatch")
        if r["lam"] is not None:
            require(r["steps"] == report["epochs"] * math.ceil(204 / 32), "Step mismatch")
        summary.append(dict(method=name, base_hits=hits[0], new_hits=hits[1], hm=hm))

    samples = report["samples"]
    require(len({s["path"] for s in samples}) == len(samples) == 8, "Demo sample mismatch")
    for sample in samples:
        require(Path(sample["path"]).name in log, "Missing sample in log")
        label, prob = sample["ours_top3"][0]
        require(label == sample["ours_top1"] and abs(prob - sample["ours_p"]) <= 0.00051,
                "Top-1 and top-3 disagree")
    delta = {key: rows[2][key] - rows[1][key] for key in ("base_acc", "new_acc", "hm")}
    return {"summary": summary, "delta_pp_vs_coop": delta}


def audit(folder: Path = ARCHIVE) -> dict:
    return verify(json.loads((folder / "results.json").read_text(encoding="utf-8")),
                  (folder / "demo.log").read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    result = audit(parser.parse_args().folder)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("PASS: metrics, task counts, training steps, demo samples and log agree.")
