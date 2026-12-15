"""Audit, statistical analysis, plotting, and report generation for FSCLIP V2 runs.

Recomputes all metrics directly from per-image predictions (``predictions.csv``)
and base-class reliability records (``class_weights.csv``), validates strict
paired-design integrity, executes paired class-level bootstrap and
leave-one-class-out sensitivity analyses, generates diagnostic plots, and writes
a reproducible ``report.md``.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from fsclip.data import harmonic_mean
from fsclip.utils import atomic_write_json, atomic_write_text

PAIR_SPECS: List[Tuple[str, str, str]] = [
    ("adaptive_vs_fixed", "adaptive", "fixed"),
    ("adaptive_vs_shuffled", "adaptive", "shuffled"),
    ("adaptive_vs_coop", "adaptive", "coop"),
    ("adaptive_vs_fusion", "adaptive", "fusion"),
    ("adaptive_vs_zero", "adaptive", "zero"),
    ("fixed_vs_coop", "fixed", "coop"),
    ("fixed_vs_fusion", "fixed", "fusion"),
    ("shuffled_vs_fixed", "shuffled", "fixed"),
]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _format_csv(fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def _mean_sample_std(vals: Sequence[float]) -> Tuple[float | None, float | None]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None, None
    arr = np.asarray(clean, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) >= 2 else None
    return mean, std


def _fmt_ms(mean: float | None, std: float | None, signed: bool = False) -> str:
    if mean is None:
        return "缺失"
    m_str = f"{mean:+.2f}" if signed else f"{mean:.2f}"
    if std is None:
        return f"{m_str} (单种子标准差不可估计)"
    return f"{m_str} ± {std:.2f}"


def _load_and_validate(run_dir: Path) -> Dict[str, Any]:
    """Load raw run artifacts and enforce strict paired-comparison integrity."""
    required = [
        "config.json", "environment.json", "support_manifest.csv",
        "class_weights.csv", "history.csv", "predictions.csv", "timings.json",
    ]
    for fname in required:
        _require((run_dir / fname).is_file(), f"Missing required artifact: {run_dir / fname}")

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    env = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    timings = json.loads((run_dir / "timings.json").read_text(encoding="utf-8"))
    eval_summary = (
        json.loads((run_dir / "eval_summary.json").read_text(encoding="utf-8"))
        if (run_dir / "eval_summary.json").is_file() else None
    )

    seeds = [int(s) for s in config["seeds"]]
    methods = list(config["methods"])
    base_names = list(config["base_classnames"])
    new_names = list(config["new_classnames"])
    lam = float(config["lam"])
    _require(len(seeds) >= 1 and len(set(seeds)) == len(seeds), "Invalid or duplicate seeds in config")
    _require(len(methods) >= 1 and len(set(methods)) == len(methods), "Invalid or duplicate methods in config")

    # ---- Support manifest & anti-leakage check ----
    with (run_dir / "support_manifest.csv").open(encoding="utf-8", newline="") as f:
        support_rows = list(csv.DictReader(f))
    support_ids = {r["image_id"] for r in support_rows}
    _require(len(support_rows) > 0, "support_manifest.csv is empty")

    # ---- Class weights validation ----
    with (run_dir / "class_weights.csv").open(encoding="utf-8", newline="") as f:
        weight_rows = list(csv.DictReader(f))
    weights_by_seed: Dict[int, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for r in weight_rows:
        s = int(r["seed"])
        c = int(r["label"])
        _require(c not in weights_by_seed[s], f"Duplicate class weight row for seed={s}, label={c}")
        _require(0 <= c < len(base_names) and r["classname"] == base_names[c],
                 f"Classname/label mismatch in class_weights.csv: {r}")
        weights_by_seed[s][c] = {
            "seed": s,
            "label": c,
            "classname": r["classname"],
            "n_images": int(r["n_images"]),
            "n_hits": int(r["n_hits"]),
            "reliability": float(r["reliability"]),
            "raw_weight": float(r["raw_weight"]),
            "adaptive_weight": float(r["adaptive_weight"]),
            "adaptive_lambda": float(r["adaptive_lambda"]),
            "shuffled_weight": float(r["shuffled_weight"]),
            "shuffled_lambda": float(r["shuffled_lambda"]),
            "shuffle_source_label": int(r["shuffle_source_label"]),
            "shuffle_source_classname": r["shuffle_source_classname"],
            "shuffle_seed": int(r["shuffle_seed"]),
            "all_weights_equal": str(r["all_weights_equal"]).lower() == "true",
        }
    _require(set(weights_by_seed.keys()) == set(seeds), "Seeds mismatch in class_weights.csv")
    for s in seeds:
        _require(set(weights_by_seed[s].keys()) == set(range(len(base_names))),
                 f"Missing base classes in class_weights.csv for seed {s}")
        w_adap = [weights_by_seed[s][c]["adaptive_weight"] for c in range(len(base_names))]
        w_shuf = [weights_by_seed[s][c]["shuffled_weight"] for c in range(len(base_names))]
        perm = [weights_by_seed[s][c]["shuffle_source_label"] for c in range(len(base_names))]
        _require(abs(float(np.mean(w_adap)) - 1.0) < 1e-5,
                 f"Adaptive weights mean != 1 for seed {s}: {np.mean(w_adap)}")
        _require(sorted(perm) == list(range(len(base_names))),
                 f"Invalid shuffle permutation for seed {s}")
        _require(np.allclose(sorted(w_adap), sorted(w_shuf), atol=1e-5, rtol=0),
                 f"Shuffled weights multiset mismatch for seed {s}")
        for c in range(len(base_names)):
            row = weights_by_seed[s][c]
            _require(abs(row["adaptive_lambda"] - lam * row["adaptive_weight"]) < 1e-4,
                     f"adaptive_lambda mismatch for seed {s}, class {c}")
            _require(abs(row["shuffled_lambda"] - lam * row["shuffled_weight"]) < 1e-4,
                     f"shuffled_lambda mismatch for seed {s}, class {c}")

    # ---- Per-image predictions validation ----
    with (run_dir / "predictions.csv").open(encoding="utf-8", newline="") as f:
        pred_rows = list(csv.DictReader(f))
    _require(len(pred_rows) > 0, "predictions.csv is empty")

    by_key: Dict[Tuple[int, str, str], Dict[str, Tuple[int, int]]] = defaultdict(dict)
    test_ids_seen = set()
    for r in pred_rows:
        s = int(r["seed"])
        m = r["method"]
        sp = r["split"]
        img_id = r["image_id"]
        yt = int(r["truth_label"])
        yp = int(r["pred_label"])
        corr = int(r["correct"])
        _require(s in seeds, f"Unexpected seed {s} in predictions.csv")
        _require(m in methods, f"Unexpected method {m!r} in predictions.csv")
        _require(sp in ("base", "new"), f"Unexpected split {sp!r} in predictions.csv")
        names = base_names if sp == "base" else new_names
        _require(0 <= yt < len(names) and r["truth_name"] == names[yt],
                 f"Invalid truth label/name in predictions.csv: {r}")
        _require(0 <= yp < len(names) and r["pred_name"] == names[yp],
                 f"Prediction outside candidate set in predictions.csv: {r}")
        _require(corr == int(yp == yt), f"Corrupted correct flag in predictions.csv: {r}")
        _require(img_id not in by_key[(s, m, sp)],
                 f"Duplicate image prediction for seed={s}, method={m}, split={sp}, image={img_id}")
        by_key[(s, m, sp)][img_id] = (yt, yp)
        test_ids_seen.add(img_id)

    _require(not (support_ids & test_ids_seen),
             "Leakage detected: test image appears in support_manifest.csv")

    # Verify every (seed, method) is present and aligned on the exact same test images and truths.
    ref_images: Dict[str, List[str]] = {}
    ref_truths: Dict[str, np.ndarray] = {}
    for sp in ("base", "new"):
        first_key = (seeds[0], methods[0], sp)
        _require(first_key in by_key and len(by_key[first_key]) > 0,
                 f"Missing predictions for {first_key}")
        ordered_ids = sorted(by_key[first_key].keys())
        truths = np.array([by_key[first_key][img][0] for img in ordered_ids], dtype=np.int64)
        ref_images[sp] = ordered_ids
        ref_truths[sp] = truths

        for s in seeds:
            for m in methods:
                k = (s, m, sp)
                _require(k in by_key, f"Missing predictions for seed={s}, method={m}, split={sp}")
                got = by_key[k]
                _require(len(got) == len(ordered_ids) and set(got.keys()) == set(ordered_ids),
                         f"Misaligned or incomplete test images for seed={s}, method={m}, split={sp}")
                got_truths = np.array([got[img][0] for img in ordered_ids], dtype=np.int64)
                _require(np.array_equal(got_truths, truths),
                         f"Ground-truth label mismatch for seed={s}, method={m}, split={sp}")

    # Build aligned boolean hit tensors: hits[split][seed][method] -> bool array [N_split]
    hits: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {"base": defaultdict(dict), "new": defaultdict(dict)}
    for sp in ("base", "new"):
        ordered_ids = ref_images[sp]
        truths = ref_truths[sp]
        for s in seeds:
            for m in methods:
                preds = np.array([by_key[(s, m, sp)][img][1] for img in ordered_ids], dtype=np.int64)
                hits[sp][s][m] = (preds == truths).astype(np.int64)

    return {
        "config": config,
        "env": env,
        "timings": timings,
        "eval_summary": eval_summary,
        "seeds": seeds,
        "methods": methods,
        "base_names": base_names,
        "new_names": new_names,
        "weights_by_seed": weights_by_seed,
        "ref_images": ref_images,
        "ref_truths": ref_truths,
        "hits": hits,
    }


def _per_class_acc(hit_vec: np.ndarray, truth_vec: np.ndarray, n_classes: int) -> np.ndarray:
    """Return per-class accuracy (%) array of shape [n_classes]."""
    out = np.empty(n_classes, dtype=np.float64)
    for c in range(n_classes):
        mask = truth_vec == c
        _require(int(mask.sum()) > 0, f"Class {c} has 0 test images")
        out[c] = 100.0 * float(hit_vec[mask].mean())
    return out


def _compute_all_metrics(bundle: Dict[str, Any], n_bootstrap: int, bootstrap_seed: int) -> Tuple[
    Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]
]:
    seeds = bundle["seeds"]
    methods = bundle["methods"]
    base_names = bundle["base_names"]
    new_names = bundle["new_names"]
    y_base = bundle["ref_truths"]["base"]
    y_new = bundle["ref_truths"]["new"]
    hits_b = bundle["hits"]["base"]
    hits_n = bundle["hits"]["new"]
    weights_by_seed = bundle["weights_by_seed"]
    n_base_cls, n_new_cls = len(base_names), len(new_names)

    # 1. Per-seed metrics (image-level and class-equal macro)
    per_seed: List[Dict[str, Any]] = []
    per_seed_map: Dict[Tuple[int, str], Dict[str, Any]] = {}
    class_acc_base: Dict[Tuple[int, str], np.ndarray] = {}
    class_acc_new: Dict[Tuple[int, str], np.ndarray] = {}

    for s in seeds:
        for m in methods:
            hb = hits_b[s][m]
            hn = hits_n[s][m]
            b_acc = 100.0 * float(hb.mean())
            n_acc = 100.0 * float(hn.mean())
            hm = harmonic_mean(b_acc, n_acc)

            cb = _per_class_acc(hb, y_base, n_base_cls)
            cn = _per_class_acc(hn, y_new, n_new_cls)
            class_acc_base[(s, m)] = cb
            class_acc_new[(s, m)] = cn
            mb = float(cb.mean())
            mn = float(cn.mean())
            mhm = harmonic_mean(mb, mn)

            rec = {
                "seed": s,
                "method": m,
                "n_base": int(len(hb)),
                "hits_base": int(hb.sum()),
                "base_acc": b_acc,
                "n_new": int(len(hn)),
                "hits_new": int(hn.sum()),
                "new_acc": n_acc,
                "hm": hm,
                "macro_base_acc": mb,
                "macro_new_acc": mn,
                "macro_hm": mhm,
            }
            per_seed.append(rec)
            per_seed_map[(s, m)] = rec

    # Cross-check against eval_summary.json written at run time.
    if bundle["eval_summary"] is not None:
        es_map = {(int(r["seed"]), r["method"]): r for r in bundle["eval_summary"]["records"]}
        _require(set(es_map.keys()) == set(per_seed_map.keys()),
                 "Seed/method set mismatch between eval_summary.json and predictions.csv")
        for key, rec in per_seed_map.items():
            es = es_map[key]
            for metric_k in ("base_acc", "new_acc", "hm"):
                _require(abs(rec[metric_k] - float(es[metric_k])) < 1e-6,
                         f"Recomputed {metric_k} disagrees with eval_summary.json for {key}")

    # 2. Method-level summary across seeds (mean and sample std ddof=1)
    method_summary: Dict[str, Dict[str, Any]] = {}
    for m in methods:
        rs = [per_seed_map[(s, m)] for s in seeds]
        entry: Dict[str, Any] = {"method": m, "n_seeds": len(seeds)}
        for k in ("base_acc", "new_acc", "hm", "macro_base_acc", "macro_new_acc", "macro_hm"):
            mean_v, std_v = _mean_sample_std([r[k] for r in rs])
            entry[f"{k}_mean"] = mean_v
            entry[f"{k}_std"] = std_v
        method_summary[m] = entry

    # 3. Paired comparisons (per seed + across-seed summary)
    active_pairs = [(label, a, b) for label, a, b in PAIR_SPECS if a in methods and b in methods]
    paired_comparisons: Dict[str, Dict[str, Any]] = {}
    paired_delta_rows: List[Dict[str, Any]] = []
    for label, a, b in active_pairs:
        seed_entries = []
        for s in seeds:
            ra, rb = per_seed_map[(s, a)], per_seed_map[(s, b)]
            row = {
                "comparison": label,
                "method_a": a,
                "method_b": b,
                "seed": s,
                "delta_base_pp": ra["base_acc"] - rb["base_acc"],
                "delta_new_pp": ra["new_acc"] - rb["new_acc"],
                "delta_hm_pp": ra["hm"] - rb["hm"],
                "delta_macro_base_pp": ra["macro_base_acc"] - rb["macro_base_acc"],
                "delta_macro_new_pp": ra["macro_new_acc"] - rb["macro_new_acc"],
                "delta_macro_hm_pp": ra["macro_hm"] - rb["macro_hm"],
            }
            seed_entries.append(row)
            paired_delta_rows.append(row)

        comp_sum: Dict[str, Any] = {"comparison": label, "method_a": a, "method_b": b, "per_seed": seed_entries}
        for dk in ("delta_base_pp", "delta_new_pp", "delta_hm_pp",
                   "delta_macro_base_pp", "delta_macro_new_pp", "delta_macro_hm_pp"):
            vals = [e[dk] for e in seed_entries]
            m_v, s_v = _mean_sample_std(vals)
            comp_sum[f"{dk}_mean"] = m_v
            comp_sum[f"{dk}_std"] = s_v
        hm_vals = [e["delta_hm_pp"] for e in seed_entries]
        n_pos = sum(v > 1e-12 for v in hm_vals)
        n_neg = sum(v < -1e-12 for v in hm_vals)
        n_zero = len(hm_vals) - n_pos - n_neg
        comp_sum["hm_sign_counts"] = {"pos": n_pos, "neg": n_neg, "zero": n_zero}
        comp_sum["hm_direction_consistent"] = bool((n_pos == len(hm_vals)) or (n_neg == len(hm_vals)))
        paired_comparisons[label] = comp_sum

    # 4. Reliability subgroup diagnostics (r < 0.5 vs r >= 0.5)
    subgroup_pairs = [(lbl, a, b) for lbl, a, b in (
        ("adaptive_vs_fixed", "adaptive", "fixed"),
        ("adaptive_vs_shuffled", "adaptive", "shuffled"),
        ("fixed_vs_coop", "fixed", "coop"),
        ("adaptive_vs_coop", "adaptive", "coop"),
    ) if a in methods and b in methods]

    subgroups_per_seed: Dict[str, Any] = {}
    for s in seeds:
        rel_arr = np.array([weights_by_seed[s][c]["reliability"] for c in range(n_base_cls)], dtype=np.float64)
        s_dict: Dict[str, Any] = {}
        for gname, mask in (("low_r_lt_0.5", rel_arr < 0.5), ("high_r_ge_0.5", rel_arr >= 0.5)):
            n_cls_g = int(mask.sum())
            if n_cls_g == 0:
                s_dict[gname] = {"n_classes": 0, "empty": True, "comparisons": {}}
                continue
            comps: Dict[str, Any] = {}
            for lbl, a, b in subgroup_pairs:
                diff = class_acc_base[(s, a)][mask] - class_acc_base[(s, b)][mask]
                comps[lbl] = {
                    "mean_base_delta_pp": float(diff.mean()),
                    "mean_a_base": float(class_acc_base[(s, a)][mask].mean()),
                    "mean_b_base": float(class_acc_base[(s, b)][mask].mean()),
                    "n_pos": int((diff > 1e-12).sum()),
                    "n_neg": int((diff < -1e-12).sum()),
                    "n_zero": int((np.abs(diff) <= 1e-12).sum()),
                }
            s_dict[gname] = {"n_classes": n_cls_g, "empty": False, "comparisons": comps}
        subgroups_per_seed[str(s)] = s_dict

    subgroups_summary: Dict[str, Any] = {}
    for gname in ("low_r_lt_0.5", "high_r_ge_0.5"):
        g_counts = [subgroups_per_seed[str(s)][gname]["n_classes"] for s in seeds]
        g_sum: Dict[str, Any] = {
            "n_classes_per_seed": g_counts,
            "mean_n_classes": float(np.mean(g_counts)),
            "comparisons": {},
        }
        for lbl, _, _ in subgroup_pairs:
            vals = [
                subgroups_per_seed[str(s)][gname]["comparisons"][lbl]["mean_base_delta_pp"]
                for s in seeds
                if not subgroups_per_seed[str(s)][gname]["empty"]
            ]
            m_v, s_v = _mean_sample_std(vals)
            g_sum["comparisons"][lbl] = {
                "mean_base_delta_pp": m_v,
                "std_base_delta_pp": s_v,
                "n_nonempty_seeds": len(vals),
            }
        subgroups_summary[gname] = g_sum

    # Per-class base summary across seeds (for scatter plot & inspection)
    per_class_base: List[Dict[str, Any]] = []
    for c, cname in enumerate(base_names):
        entry = {
            "label": c,
            "classname": cname,
            "n_test_images": int((y_base == c).sum()),
            "mean_reliability": float(np.mean([weights_by_seed[s][c]["reliability"] for s in seeds])),
            "mean_adaptive_weight": float(np.mean([weights_by_seed[s][c]["adaptive_weight"] for s in seeds])),
        }
        for m in methods:
            entry[f"{m}_base_acc_mean"] = float(np.mean([class_acc_base[(s, m)][c] for s in seeds]))
        if "adaptive" in methods and "fixed" in methods:
            entry["adaptive_minus_fixed_pp"] = entry["adaptive_base_acc_mean"] - entry["fixed_base_acc_mean"]
        if "adaptive" in methods and "shuffled" in methods:
            entry["adaptive_minus_shuffled_pp"] = entry["adaptive_base_acc_mean"] - entry["shuffled_base_acc_mean"]
        per_class_base.append(entry)

    # 5. Paired class-level bootstrap (Section 6.4)
    # Precompute class image counts and per-class hit counts for fast vectorized bootstrap.
    base_counts = np.bincount(y_base, minlength=n_base_cls).astype(np.float64)
    new_counts = np.bincount(y_new, minlength=n_new_cls).astype(np.float64)

    # Shape: [n_seeds, n_methods, n_classes]
    base_succ = np.zeros((len(seeds), len(methods), n_base_cls), dtype=np.float64)
    new_succ = np.zeros((len(seeds), len(methods), n_new_cls), dtype=np.float64)
    for si, s in enumerate(seeds):
        for mi, m in enumerate(methods):
            hb = hits_b[s][m]
            hn = hits_n[s][m]
            for c in range(n_base_cls):
                base_succ[si, mi, c] = hb[y_base == c].sum()
            for c in range(n_new_cls):
                new_succ[si, mi, c] = hn[y_new == c].sum()

    rng = np.random.default_rng(bootstrap_seed)
    w_base = rng.multinomial(n_base_cls, np.full(n_base_cls, 1.0 / n_base_cls), size=n_bootstrap).astype(np.float64)
    w_new = rng.multinomial(n_new_cls, np.full(n_new_cls, 1.0 / n_new_cls), size=n_bootstrap).astype(np.float64)

    denom_b = (w_base * base_counts).sum(axis=1)  # [B]
    denom_n = (w_new * new_counts).sum(axis=1)    # [B]

    # Compute Base, New, HM across all B draws, seeds, methods: shape [B, S, M]
    b_boot = 100.0 * np.einsum("bc,smc->bsm", w_base, base_succ) / denom_b[:, None, None]
    n_boot = 100.0 * np.einsum("bc,smc->bsm", w_new, new_succ) / denom_n[:, None, None]
    sum_bn = b_boot + n_boot
    hm_boot = np.where(sum_bn > 0.0, 2.0 * b_boot * n_boot / np.maximum(sum_bn, 1e-12), 0.0)

    meth_idx = {m: i for i, m in enumerate(methods)}
    bootstrap_out: Dict[str, Any] = {
        "resamples": int(n_bootstrap),
        "bootstrap_seed": int(bootstrap_seed),
        "note": (
            "Paired class-level bootstrap independently within Base and New. All methods "
            "and training seeds share identical class draws in each resample. Intervals "
            "reflect test-class composition sensitivity of fixed trained prompts; "
            "training-seed variability is reported separately across seeds."
        ),
        "comparisons": {},
    }
    for label, a, b in active_pairs:
        ia, ib = meth_idx[a], meth_idx[b]
        comp_boot: Dict[str, Any] = {}
        for mkey, arr in (("base_delta_pp", b_boot), ("new_delta_pp", n_boot), ("hm_delta_pp", hm_boot)):
            # Per-seed deltas: [B, S]; seed-averaged delta: [B]
            diff_bs = arr[:, :, ia] - arr[:, :, ib]
            diff_mean = diff_bs.mean(axis=1)
            q_lo, q_hi = np.percentile(diff_mean, [2.5, 97.5])
            comp_boot[mkey] = {
                "seed_avg_ci95": [float(q_lo), float(q_hi)],
                "crosses_zero": bool(q_lo <= 0.0 <= q_hi),
                "per_seed_ci95": {
                    str(seeds[si]): [float(x) for x in np.percentile(diff_bs[:, si], [2.5, 97.5])]
                    for si in range(len(seeds))
                },
            }
        bootstrap_out["comparisons"][label] = comp_boot

    # 6. Leave-One-Class-Out (LOCO) sensitivity (Section 6.5)
    loco_rows: List[Dict[str, Any]] = []
    has_main = ("adaptive" in methods and "fixed" in methods)
    has_mech = ("adaptive" in methods and "shuffled" in methods)
    full_main_hm = paired_comparisons["adaptive_vs_fixed"]["delta_hm_pp_mean"] if has_main else None
    full_mech_hm = paired_comparisons["adaptive_vs_shuffled"]["delta_hm_pp_mean"] if has_mech else None

    for sp, names_sp, total_b_counts, total_n_counts in (
        ("base", base_names, base_counts, new_counts),
        ("new", new_names, base_counts, new_counts),
    ):
        for c, cname in enumerate(names_sp):
            per_seed_main_b, per_seed_main_n, per_seed_main_hm = [], [], []
            per_seed_mech_hm = []
            for si in range(len(seeds)):
                # Compute Base and New accuracy with class c removed from split sp
                if sp == "base":
                    b_den = float(total_b_counts.sum() - total_b_counts[c])
                    n_den = float(total_n_counts.sum())
                    b_accs = 100.0 * (base_succ[si].sum(axis=1) - base_succ[si, :, c]) / b_den
                    n_accs = 100.0 * new_succ[si].sum(axis=1) / n_den
                else:
                    b_den = float(total_b_counts.sum())
                    n_den = float(total_n_counts.sum() - total_n_counts[c])
                    b_accs = 100.0 * base_succ[si].sum(axis=1) / b_den
                    n_accs = 100.0 * (new_succ[si].sum(axis=1) - new_succ[si, :, c]) / n_den
                hms = [harmonic_mean(float(b_accs[mi]), float(n_accs[mi])) for mi in range(len(methods))]
                if has_main:
                    ia, ib = meth_idx["adaptive"], meth_idx["fixed"]
                    per_seed_main_b.append(float(b_accs[ia] - b_accs[ib]))
                    per_seed_main_n.append(float(n_accs[ia] - n_accs[ib]))
                    per_seed_main_hm.append(float(hms[ia] - hms[ib]))
                if has_mech:
                    ia, is_ = meth_idx["adaptive"], meth_idx["shuffled"]
                    per_seed_mech_hm.append(float(hms[ia] - hms[is_]))

            row: Dict[str, Any] = {
                "removed_split": sp,
                "removed_label": c,
                "removed_classname": cname,
                "n_removed_images": int(base_counts[c] if sp == "base" else new_counts[c]),
            }
            if has_main:
                d_hm = float(np.mean(per_seed_main_hm))
                row["adaptive_minus_fixed_base_pp"] = float(np.mean(per_seed_main_b))
                row["adaptive_minus_fixed_new_pp"] = float(np.mean(per_seed_main_n))
                row["adaptive_minus_fixed_hm_pp"] = d_hm
                assert full_main_hm is not None
                row["hm_delta_shift_pp"] = d_hm - full_main_hm
                row["sign_flip_vs_full"] = int((d_hm * full_main_hm) < 0.0)
            if has_mech:
                d_m = float(np.mean(per_seed_mech_hm))
                row["adaptive_minus_shuffled_hm_pp"] = d_m
                assert full_mech_hm is not None
                row["mech_sign_flip_vs_full"] = int((d_m * full_mech_hm) < 0.0)
            loco_rows.append(row)

    loco_summary: Dict[str, Any] = {}
    if has_main and loco_rows:
        hm_vals = [r["adaptive_minus_fixed_hm_pp"] for r in loco_rows]
        by_shift = sorted(loco_rows, key=lambda r: abs(r["hm_delta_shift_pp"]), reverse=True)
        loco_summary = {
            "full_adaptive_minus_fixed_hm_pp": full_main_hm,
            "min_hm_delta_pp": float(min(hm_vals)),
            "max_hm_delta_pp": float(max(hm_vals)),
            "n_sign_flips": int(sum(r["sign_flip_vs_full"] for r in loco_rows)),
            "top_influential_classes": [
                {
                    "split": r["removed_split"],
                    "classname": r["removed_classname"],
                    "n_images": r["n_removed_images"],
                    "loco_hm_delta_pp": r["adaptive_minus_fixed_hm_pp"],
                    "shift_pp": r["hm_delta_shift_pp"],
                }
                for r in by_shift[:5]
            ],
        }

    # 7. Compute & Cache summary (Section 6.6)
    timings = bundle["timings"]
    all_enc = (
        timings.get("feature_encoding", {}).get("train_val", [])
        + timings.get("feature_encoding", {}).get("test", [])
    )
    cold_enc_s = sum(e["encode_time_s"] for e in all_enc if e.get("n_encoded", 0) > 0)
    warm_enc_s = sum(e["encode_time_s"] for e in all_enc if e.get("n_encoded", 0) == 0)
    total_hits = sum(int(e.get("n_hits", 0)) for e in all_enc)
    total_encoded = sum(int(e.get("n_encoded", 0)) for e in all_enc)

    train_by_m: Dict[str, List[float]] = defaultdict(list)
    for t in timings.get("training", []):
        train_by_m[t["method"]].append(float(t["train_time_s"]))
    infer_by_m: Dict[str, List[float]] = defaultdict(list)
    for t in timings.get("inference", []):
        infer_by_m[t["method"]].append(float(t["infer_time_s"]))
    weight_times = [float(w["weight_time_s"]) for w in timings.get("weight_estimation", [])]

    compute_summary = {
        "parameters": timings.get("parameters", {}),
        "feature_encoding_cold_s": float(cold_enc_s),
        "feature_encoding_warm_cache_s": float(warm_enc_s),
        "cache_image_hits": int(total_hits),
        "cache_image_encoded": int(total_encoded),
        "weight_estimation_total_s": float(sum(weight_times)),
        "weight_estimation_mean_per_seed_s": float(np.mean(weight_times)) if weight_times else 0.0,
        "train_time_mean_s": {m: float(np.mean(v)) for m, v in train_by_m.items()},
        "train_time_total_s": {m: float(np.sum(v)) for m, v in train_by_m.items()},
        "infer_time_mean_s": {m: float(np.mean(v)) for m, v in infer_by_m.items()},
        "zero_shot_note": timings.get("zero_shot_note", ""),
    }

    all_eq_seeds = [
        s for s in seeds if weights_by_seed[s][0]["all_weights_equal"]
    ]

    metrics = {
        "config_fingerprint": bundle["config"]["config_fingerprint"],
        "dataset": bundle["config"]["dataset"],
        "split_source": bundle["config"]["split_source"],
        "is_smoke": bool(bundle["config"]["is_smoke"]),
        "shots": int(bundle["config"]["shots"]),
        "seeds": seeds,
        "methods": methods,
        "n_base_classes": n_base_cls,
        "n_new_classes": n_new_cls,
        "n_test_base": int(len(y_base)),
        "n_test_new": int(len(y_new)),
        "all_weights_equal_seeds": all_eq_seeds,
        "per_seed": per_seed,
        "method_summary": method_summary,
        "paired_comparisons": paired_comparisons,
        "reliability_subgroups": {
            "per_seed": subgroups_per_seed,
            "summary": subgroups_summary,
        },
        "per_class_base": per_class_base,
        "leave_one_class_out_summary": loco_summary,
        "compute": compute_summary,
    }
    return metrics, paired_delta_rows, bootstrap_out, loco_rows


def _generate_plots(run_dir: Path, metrics: Dict[str, Any], bootstrap: Dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds = metrics["seeds"]
    methods = metrics["methods"]
    per_seed_map = {(r["seed"], r["method"]): r for r in metrics["per_seed"]}
    colors = {
        "zero": "#6b7280",
        "coop": "#2563eb",
        "fixed": "#d97706",
        "adaptive": "#059669",
        "shuffled": "#dc2626",
        "fusion": "#7c3aed",
    }

    # Figure 1: Paired HM across seeds + paired deltas
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    ax0, ax1 = axes
    x_pos = np.arange(len(methods))
    for s in seeds:
        ys = [per_seed_map[(s, m)]["hm"] for m in methods]
        ax0.plot(x_pos, ys, marker="o", alpha=0.55, linewidth=1.2, label=f"seed {s}")
    means = [metrics["method_summary"][m]["hm_mean"] for m in methods]
    ax0.plot(x_pos, means, marker="s", color="black", linewidth=2.4, markersize=6, label="mean")
    ax0.set_xticks(x_pos)
    ax0.set_xticklabels(methods, rotation=20)
    ax0.set_ylabel("Image-level HM (%)")
    ax0.set_title("Paired HM Across Seeds")
    ax0.grid(alpha=0.3)
    ax0.legend(fontsize=8)

    comp_keys = [k for k in ("adaptive_vs_fixed", "adaptive_vs_shuffled", "adaptive_vs_coop", "adaptive_vs_fusion")
                 if k in metrics["paired_comparisons"]]
    if comp_keys:
        cx = np.arange(len(comp_keys))
        c_means = [metrics["paired_comparisons"][k]["delta_hm_pp_mean"] for k in comp_keys]
        c_labels = [k.replace("_vs_", " - ") for k in comp_keys]
        bars = ax1.bar(cx, c_means, color=["#059669", "#dc2626", "#2563eb", "#7c3aed"][:len(comp_keys)], alpha=0.75)
        for ci, k in enumerate(comp_keys):
            for e in metrics["paired_comparisons"][k]["per_seed"]:
                ax1.scatter(ci, e["delta_hm_pp"], color="black", s=26, zorder=5)
            ci95 = bootstrap["comparisons"][k]["hm_delta_pp"]["seed_avg_ci95"]
            ax1.plot([ci, ci], [ci95[0], ci95[1]], color="black", linewidth=1.8, zorder=4)
        ax1.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax1.set_xticks(cx)
        ax1.set_xticklabels(c_labels, rotation=18)
        ax1.set_ylabel("HM Delta (pp)")
        ax1.set_title("Paired HM Deltas (mean, seeds, 95% class CI)", fontsize=10.5)
        ax1.grid(alpha=0.3, axis="y")
    fig.suptitle(f"FSCLIP V2 ({metrics['dataset']}, K={metrics['shots']}, {metrics['split_source']})")
    fig.tight_layout()
    fig.savefig(run_dir / "fig_paired_hm.png", dpi=160)
    plt.close(fig)

    # Figure 2: Reliability vs Base accuracy delta scatter plot
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    if metrics["per_class_base"] and "adaptive_minus_fixed_pp" in metrics["per_class_base"][0]:
        rs = np.array([c["mean_reliability"] for c in metrics["per_class_base"]], dtype=float)
        ds = np.array([c["adaptive_minus_fixed_pp"] for c in metrics["per_class_base"]], dtype=float)
        ns = np.array([c["n_test_images"] for c in metrics["per_class_base"]], dtype=float)
        low_m = rs < 0.5
        ax.scatter(rs[low_m], ds[low_m], s=25 + ns[low_m] * 0.6, color="#dc2626", alpha=0.8, label="r < 0.5 (low reliability)")
        ax.scatter(rs[~low_m], ds[~low_m], s=25 + ns[~low_m] * 0.6, color="#2563eb", alpha=0.8, label="r >= 0.5")
        ax.axvline(0.5, color="#6b7280", linestyle=":", linewidth=1.2)
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_xlabel("Mean Frozen-CLIP Training Reliability r_c")
        ax.set_ylabel("Base Accuracy Delta: adaptive - fixed (pp)")
        ax.set_title("Per-Class Reliability vs Base Accuracy Change (marker size ~ test images)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run_dir / "fig_reliability_vs_base_delta.png", dpi=160)
    plt.close(fig)

    # Figure 3: Base / New trade-off with iso-HM contours
    fig, ax = plt.subplots(figsize=(7.0, 5.4))
    all_b = [r["base_acc"] for r in metrics["per_seed"]]
    all_n = [r["new_acc"] for r in metrics["per_seed"]]
    b_lo, b_hi = max(0.0, min(all_b) - 5.0), min(100.0, max(all_b) + 5.0)
    n_lo, n_hi = max(0.0, min(all_n) - 5.0), min(100.0, max(all_n) + 5.0)
    if b_hi - b_lo < 5.0:
        b_lo, b_hi = max(0.0, b_lo - 3.0), min(100.0, b_hi + 3.0)
    if n_hi - n_lo < 5.0:
        n_lo, n_hi = max(0.0, n_lo - 3.0), min(100.0, n_hi + 3.0)
    gb, gn = np.meshgrid(np.linspace(b_lo, b_hi, 100), np.linspace(n_lo, n_hi, 100))
    ghm = np.where((gb + gn) > 0, 2 * gb * gn / np.maximum(gb + gn, 1e-12), 0.0)
    cs = ax.contour(gb, gn, ghm, levels=8, colors="#d1d5db", linewidths=0.9)
    ax.clabel(cs, fmt="HM %.0f", fontsize=7, inline=True)

    for m in methods:
        ms = metrics["method_summary"][m]
        col = colors.get(m, "#111827")
        bx = [per_seed_map[(s, m)]["base_acc"] for s in seeds]
        ny = [per_seed_map[(s, m)]["new_acc"] for s in seeds]
        ax.scatter(bx, ny, color=col, alpha=0.35, s=26)
        ax.errorbar(
            ms["base_acc_mean"], ms["new_acc_mean"],
            xerr=ms["base_acc_std"] or 0.0, yerr=ms["new_acc_std"] or 0.0,
            fmt="o", color=col, markersize=7, capsize=3, label=f"{m} (HM {ms['hm_mean']:.2f})",
        )
    ax.set_xlabel("Base Accuracy (%)")
    ax.set_ylabel("New Accuracy (%)")
    ax.set_title("Base / New Trade-off (mean ± sample std over seeds)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(run_dir / "fig_base_new_tradeoff.png", dpi=160)
    plt.close(fig)


def _generate_report(
    run_dir: Path,
    bundle: Dict[str, Any],
    metrics: Dict[str, Any],
    bootstrap: Dict[str, Any],
) -> str:
    cfg = bundle["config"]
    env = bundle["env"]
    methods = metrics["methods"]
    seeds = metrics["seeds"]
    ms = metrics["method_summary"]
    pc = metrics["paired_comparisons"]
    sg = metrics["reliability_subgroups"]
    comp = metrics["compute"]

    lines: List[str] = []
    title_tag = "【合成烟测——严禁计入正式实验】" if metrics["is_smoke"] else "正式实验报告"
    lines.append(f"# FSCLIP V2 类别自适应一致性约束 — {title_tag}")
    lines.append("")
    lines.append(f"- **数据集与划分**: `{cfg['dataset']}` / `{cfg['split_source']}` (请求策略 `{cfg['split_policy']}`)")
    lines.append(f"- **配置指纹**: `{cfg['config_fingerprint']}`")
    lines.append(f"- **规模**: Base {metrics['n_base_classes']} 类 ({metrics['n_test_base']} 测试图) / "
                 f"New {metrics['n_new_classes']} 类 ({metrics['n_test_new']} 测试图)")
    lines.append(f"- **超参数**: K={cfg['shots']}, seeds={seeds}, epochs={cfg['epochs']}, "
                 f"batch_size={cfg['batch_size']}, n_views={cfg['n_views']}, "
                 f"λ₀={cfg['lam']:g}, ε={cfg['eps']:g}, lr={cfg['lr']:g}")
    lines.append(f"- **环境**: Python {env.get('python')}, PyTorch {env.get('torch')}, "
                 f"torchvision {env.get('torchvision')}, CLIP `{env.get('clip_commit')}`, "
                 f"device `{env.get('device')}`")
    lines.append("")
    if metrics["all_weights_equal_seeds"]:
        lines.append(
            f"> [!WARNING]\n> 种子 {metrics['all_weights_equal_seeds']} 上全部基础类可靠性相同，"
            "自适应权重全为 1，因此 `shuffled` 对照在该种子上不具区分力。"
        )
        lines.append("")

    # 1. Main Results Table
    lines.append("## 1. 汇总结果（逐种子计算后汇总均值与样本标准差 ddof=1）")
    lines.append("")
    lines.append("> 注：`zero` 为确定性零样本评估，复用一次前向结果并与每个种子配对，不计作多次独立训练。")
    lines.append("")
    lines.append("| 方法 | Base (%) | New (%) | HM (%) | Macro-Base (%) | Macro-New (%) | Macro-HM (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for m in methods:
        r = ms[m]
        lines.append(
            f"| `{m}` | {_fmt_ms(r['base_acc_mean'], r['base_acc_std'])} | "
            f"{_fmt_ms(r['new_acc_mean'], r['new_acc_std'])} | "
            f"{_fmt_ms(r['hm_mean'], r['hm_std'])} | "
            f"{_fmt_ms(r['macro_base_acc_mean'], r['macro_base_acc_std'])} | "
            f"{_fmt_ms(r['macro_new_acc_mean'], r['macro_new_acc_std'])} | "
            f"{_fmt_ms(r['macro_hm_mean'], r['macro_hm_std'])} |"
        )
    lines.append("")

    # 2. Per-Seed Breakdown
    lines.append("## 2. 逐种子明细")
    lines.append("")
    lines.append("| Seed | 方法 | Base命中 | Base (%) | New命中 | New (%) | HM (%) | Macro-HM (%) |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for r in metrics["per_seed"]:
        lines.append(
            f"| {r['seed']} | `{r['method']}` | {r['hits_base']}/{r['n_base']} | {r['base_acc']:.2f} | "
            f"{r['hits_new']}/{r['n_new']} | {r['new_acc']:.2f} | {r['hm']:.2f} | {r['macro_hm']:.2f} |"
        )
    lines.append("")

    # 3. Paired Comparisons + Paired Class Bootstrap
    lines.append(f"## 3. 配对差值（百分点）与类别配对 Bootstrap（B={bootstrap['resamples']}, seed={bootstrap['bootstrap_seed']}）")
    lines.append("")
    lines.append(
        "> 注：类别配对 Bootstrap 反映固定训练结果对测试类别构成的敏感性；"
        "训练随机性由逐种子差值与样本标准差单独刻画。"
    )
    lines.append("")
    lines.append("| 配对比较 | ΔBase (pp) | ΔNew (pp) | ΔHM (pp) | ΔHM 95% 类别Bootstrap区间 | ΔMacro-HM (pp) | 种子方向一致 |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for label, comp_r in pc.items():
        ci = bootstrap["comparisons"][label]["hm_delta_pp"]["seed_avg_ci95"]
        ci_str = f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"
        dir_str = f"{'是' if comp_r['hm_direction_consistent'] else '否'} (+{comp_r['hm_sign_counts']['pos']}/-{comp_r['hm_sign_counts']['neg']}/0:{comp_r['hm_sign_counts']['zero']})"
        lines.append(
            f"| `{label.replace('_vs_', ' - ')}` | "
            f"{_fmt_ms(comp_r['delta_base_pp_mean'], comp_r['delta_base_pp_std'], signed=True)} | "
            f"{_fmt_ms(comp_r['delta_new_pp_mean'], comp_r['delta_new_pp_std'], signed=True)} | "
            f"{_fmt_ms(comp_r['delta_hm_pp_mean'], comp_r['delta_hm_pp_std'], signed=True)} | "
            f"{ci_str} | "
            f"{_fmt_ms(comp_r['delta_macro_hm_pp_mean'], comp_r['delta_macro_hm_pp_std'], signed=True)} | "
            f"{dir_str} |"
        )
    lines.append("")

    # 4. Reliability Subgroup Diagnostic (H1)
    lines.append("## 4. 可靠性分组诊断（r < 0.5 vs r >= 0.5，类别等权，仅作诊断）")
    lines.append("")
    lines.append("| 分组 | 各种子类别数 | adaptive - fixed ΔBase (pp) | adaptive - shuffled ΔBase (pp) | fixed - coop ΔBase (pp) |")
    lines.append("|---|---|---:|---:|---:|")
    for gname, gtitle in (("low_r_lt_0.5", "低可靠组 (r < 0.5)"), ("high_r_ge_0.5", "其余组 (r >= 0.5)")):
        gs = sg["summary"][gname]
        c_af = gs["comparisons"].get("adaptive_vs_fixed", {})
        c_as = gs["comparisons"].get("adaptive_vs_shuffled", {})
        c_fc = gs["comparisons"].get("fixed_vs_coop", {})
        lines.append(
            f"| {gtitle} | {gs['n_classes_per_seed']} | "
            f"{_fmt_ms(c_af.get('mean_base_delta_pp'), c_af.get('std_base_delta_pp'), signed=True)} | "
            f"{_fmt_ms(c_as.get('mean_base_delta_pp'), c_as.get('std_base_delta_pp'), signed=True)} | "
            f"{_fmt_ms(c_fc.get('mean_base_delta_pp'), c_fc.get('std_base_delta_pp'), signed=True)} |"
        )
    lines.append("")
    lines.append("逐种子正负变化类数（`adaptive - fixed`）：")
    for s in seeds:
        s_sg = sg["per_seed"][str(s)]
        parts = []
        for gname, gtitle in (("low_r_lt_0.5", "r<0.5"), ("high_r_ge_0.5", "r>=0.5")):
            g = s_sg[gname]
            if g["empty"] or "adaptive_vs_fixed" not in g["comparisons"]:
                parts.append(f"{gtitle}: 空组/缺失")
            else:
                c = g["comparisons"]["adaptive_vs_fixed"]
                parts.append(
                    f"{gtitle} (n={g['n_classes']}): {c['mean_base_delta_pp']:+.2f} pp "
                    f"(+{c['n_pos']}/-{c['n_neg']}/0:{c['n_zero']})"
                )
        lines.append(f"- Seed {s}: " + "；".join(parts))
    lines.append("")

    # 5. Leave-One-Class-Out Sensitivity
    loco = metrics.get("leave_one_class_out_summary", {})
    if loco:
        lines.append("## 5. 逐类留一敏感性分析（Leave-One-Class-Out，仅诊断不删类）")
        lines.append("")
        lines.append(
            f"- 全量 `adaptive - fixed` HM 差值: **{loco['full_adaptive_minus_fixed_hm_pp']:+.2f} pp**"
        )
        lines.append(
            f"- 逐一移除单类测试集后的 HM 差值范围: **[{loco['min_hm_delta_pp']:+.2f}, {loco['max_hm_delta_pp']:+.2f}] pp**，"
            f"符号翻转次数: **{loco['n_sign_flips']}**"
        )
        lines.append("- 影响幅度最大的前 5 个类别：")
        for item in loco["top_influential_classes"]:
            lines.append(
                f"  - `{item['split']}` / `{item['classname']}` (n={item['n_images']}): "
                f"移除后 ΔHM = {item['loco_hm_delta_pp']:+.2f} pp (变化 {item['shift_pp']:+.2f} pp)"
            )
        lines.append("")

    # 6. Compute & Cache
    lines.append("## 6. 计算代价与缓存统计")
    lines.append("")
    params = comp.get("parameters", {})
    lines.append(f"- 可训练参数量: **{params.get('trainable_params', 'n/a')}** / 冻结主干参数量: {params.get('frozen_clip_params', 'n/a')}")
    lines.append(f"- 特征编码耗时: 冷启动编码 **{comp['feature_encoding_cold_s']:.2f}s** / "
                 f"缓存命中加载 **{comp['feature_encoding_warm_cache_s']:.3f}s** "
                 f"(缓存命中图次 {comp['cache_image_hits']}，新编码图次 {comp['cache_image_encoded']})")
    lines.append(f"- 权重估计耗时: 总计 **{comp['weight_estimation_total_s']:.4f}s** "
                 f"(每种子均值 {comp['weight_estimation_mean_per_seed_s']:.4f}s)")
    lines.append("- 各方法平均单种子训练/推理耗时：")
    for m in methods:
        tr_s = comp["train_time_mean_s"].get(m, 0.0)
        in_s = comp["infer_time_mean_s"].get(m, 0.0)
        lines.append(f"  - `{m}`: 训练 {tr_s:.2f}s，推理 {in_s:.3f}s")
    lines.append("")

    # 7. Honest Interpretation (Section 6 Rules)
    lines.append("## 7. 假设检验与审慎判读")
    lines.append("")
    if "adaptive_vs_fixed" in pc:
        af = pc["adaptive_vs_fixed"]
        af_ci = bootstrap["comparisons"]["adaptive_vs_fixed"]["hm_delta_pp"]
        low_af = sg["summary"]["low_r_lt_0.5"]["comparisons"].get("adaptive_vs_fixed", {}).get("mean_base_delta_pp")
        lines.append(
            f"- **主比较 (`adaptive - fixed`)**: 图像级 ΔHM = {af['delta_hm_pp_mean']:+.2f} pp "
            f"(ΔBase = {af['delta_base_pp_mean']:+.2f} pp, ΔNew = {af['delta_new_pp_mean']:+.2f} pp)，"
            f"类别 Bootstrap 95% 区间 [{af_ci['seed_avg_ci95'][0]:+.2f}, {af_ci['seed_avg_ci95'][1]:+.2f}] pp，"
            f"Macro-HM 差值 = {af['delta_macro_hm_pp_mean']:+.2f} pp。"
        )
        caveats = []
        if af_ci["crosses_zero"]:
            caveats.append("95% 类别 Bootstrap 区间跨零")
        if not af["hm_direction_consistent"]:
            caveats.append("不同训练种子间 HM 差值方向不一致")
        if (af["delta_hm_pp_mean"] * af["delta_macro_hm_pp_mean"]) < 0:
            caveats.append("图像级 HM 与类别等权 Macro-HM 方向反转")
        if low_af is not None and low_af > 0 and af["delta_new_pp_mean"] < 0:
            caveats.append("低可靠组 Base 恢复伴随 New 下滑，体现适配与迁移权衡")
        if caveats:
            lines.append(f"- **H1 限制条件**: {'；'.join(caveats)}。结论必须审慎限定，不可声称全面或统计显著领先。")
        elif af["delta_hm_pp_mean"] <= 0:
            lines.append("- **H1 判读**: 未观察到相对固定约束的图像级 HM 净增益（负结果/无优势）。")
        else:
            lines.append("- **H1 判读**: 主指标与宏平均方向一致且跨种子方向一致，仍需独立数据集验证。")

    if "adaptive_vs_shuffled" in pc:
        as_ = pc["adaptive_vs_shuffled"]
        as_ci = bootstrap["comparisons"]["adaptive_vs_shuffled"]["hm_delta_pp"]
        lines.append(
            f"- **机制比较 (`adaptive - shuffled`)**: ΔHM = {as_['delta_hm_pp_mean']:+.2f} pp "
            f"(ΔBase = {as_['delta_base_pp_mean']:+.2f} pp, ΔNew = {as_['delta_new_pp_mean']:+.2f} pp)，"
            f"95% 区间 [{as_ci['seed_avg_ci95'][0]:+.2f}, {as_ci['seed_avg_ci95'][1]:+.2f}] pp。"
        )
        if as_ci["crosses_zero"] or not as_["hm_direction_consistent"] or as_["delta_hm_pp_mean"] <= 0:
            lines.append(
                "- **H2 判读**: 自适应权重与随机打乱权重尚无法稳健区分，不能将变化归因于可靠性与类别的精确对应（机制证据不足）。"
            )
        else:
            lines.append(
                "- **H2 判读**: 在当前配置下自适应权重高于随机打乱对照，支持权重-类别对应关系起作用，仍需独立数据集复验。"
            )

    if "adaptive_vs_fusion" in pc:
        afus = pc["adaptive_vs_fusion"]
        lines.append(
            f"- **融合对照 (`adaptive - fusion`)**: ΔHM = {afus['delta_hm_pp_mean']:+.2f} pp "
            f"(fusion HM = {ms['fusion']['hm_mean']:.2f}%)，用于衡量一致性训练相对零样本+CoOp等权 logits 融合的实际收益。"
        )
    lines.append("")
    lines.append("## 8. 诊断图表")
    lines.append("")
    lines.append("- `fig_paired_hm.png`: 逐种子配对 HM 与配对差值图")
    lines.append("- `fig_reliability_vs_base_delta.png`: 类别训练可靠性与 Base 准确率变化散点图")
    lines.append("- `fig_base_new_tradeoff.png`: Base/New 权衡与等 HM 轮廓图")
    lines.append("")
    return "\n".join(lines)


def verify_run(run_dir: Path) -> Dict[str, Any]:
    """Recompute all metrics from raw CSVs and verify exact agreement with saved ``metrics.json``."""
    metrics_path = run_dir / "metrics.json"
    _require(metrics_path.is_file(), f"Missing metrics.json for verification: {metrics_path}")
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    bundle = _load_and_validate(run_dir)
    recomputed, _, _, _ = _compute_all_metrics(bundle, n_bootstrap=10, bootstrap_seed=42)

    _require(saved.get("config_fingerprint") == recomputed["config_fingerprint"],
             "config_fingerprint mismatch in metrics.json")
    _require(len(saved.get("per_seed", [])) == len(recomputed["per_seed"]),
             "per_seed length mismatch in metrics.json")

    saved_ps = {(int(r["seed"]), r["method"]): r for r in saved["per_seed"]}
    for rec in recomputed["per_seed"]:
        key = (int(rec["seed"]), rec["method"])
        _require(key in saved_ps, f"Missing {key} in saved metrics.json")
        srec = saved_ps[key]
        for k in ("hits_base", "hits_new", "n_base", "n_new"):
            _require(int(srec[k]) == int(rec[k]), f"Mismatch in {k} for {key}")
        for k in ("base_acc", "new_acc", "hm", "macro_base_acc", "macro_new_acc", "macro_hm"):
            _require(abs(float(srec[k]) - float(rec[k])) < 1e-6,
                     f"Mismatch in {k} for {key}: saved={srec[k]} recomputed={rec[k]}")

    for m, mrec in recomputed["method_summary"].items():
        _require(m in saved.get("method_summary", {}), f"Missing method_summary[{m}]")
        srec = saved["method_summary"][m]
        for k in ("base_acc_mean", "new_acc_mean", "hm_mean", "macro_hm_mean"):
            _require(abs(float(srec[k]) - float(mrec[k])) < 1e-6,
                     f"Mismatch in method_summary[{m}][{k}]")
    return recomputed


def analyze_run(
    run_dir: Path,
    n_bootstrap: int = 10000,
    bootstrap_seed: int = 42,
    verify: bool = True,
) -> Dict[str, Any]:
    """Run full audit, statistical analysis, plotting, and report generation."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    bundle = _load_and_validate(run_dir)
    metrics, paired_rows, bootstrap_out, loco_rows = _compute_all_metrics(
        bundle, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed
    )

    atomic_write_json(metrics, str(run_dir / "metrics.json"))
    atomic_write_json(bootstrap_out, str(run_dir / "bootstrap.json"))
    if paired_rows:
        atomic_write_text(_format_csv(list(paired_rows[0].keys()), paired_rows),
                          str(run_dir / "paired_deltas.csv"))
    if loco_rows:
        atomic_write_text(_format_csv(list(loco_rows[0].keys()), loco_rows),
                          str(run_dir / "leave_one_class_out.csv"))

    _generate_plots(run_dir, metrics, bootstrap_out)
    report_md = _generate_report(run_dir, bundle, metrics, bootstrap_out)
    atomic_write_text(report_md, str(run_dir / "report.md"))

    if verify:
        verify_run(run_dir)
    return metrics


def get_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="Experiment directory created by run_adaptive.py")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--bootstrap-seed", type=int, default=42)
    ap.add_argument("--verify", action="store_true", help="Cross-check recomputed metrics against saved files")
    ap.add_argument("--verify-only", action="store_true", help="Only verify existing metrics.json without rewriting")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> Dict[str, Any]:
    args = get_args(argv)
    if args.verify_only:
        res = verify_run(args.run)
        print(f"PASS: verified {args.run} ({len(res['per_seed'])} seed-method entries).")
        return res
    res = analyze_run(args.run, n_bootstrap=args.bootstrap, bootstrap_seed=args.bootstrap_seed, verify=args.verify)
    print(f"Analyzed {args.run}: {len(res['per_seed'])} seed-method entries, report -> {args.run / 'report.md'}")
    if args.verify:
        print("PASS: per-image recomputation, weight invariants, and metrics.json audit agreed.")
    return res


if __name__ == "__main__":
    main()
