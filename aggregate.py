"""Aggregate result JSONs into mean ± std tables (and plots).

lambda for "ours" is selected per (dataset, K) by the mean *base-class validation*
accuracy over seeds -- new classes are never used for model selection.

  python aggregate.py --results outputs/results --out outputs/summary
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

METHOD_NAMES = {"zeroshot_clip": "Zero-shot CLIP", "linear_probe": "Linear probe",
                "coop": "CoOp (λ=0)", "ours": "Ours"}


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None, "—"
    a = np.asarray(vals, float)
    return float(a.mean()), float(a.std()), (f"{a.mean():.2f} ± {a.std():.2f}" if len(a) > 1 else f"{a.mean():.2f}")


def load(results_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        js = json.load(open(f))
        for r in js["records"]:
            rows.append({**r, "dataset": js["dataset"], "shots": js["shots"], "seed": js["seed"],
                         "split_source": js.get("split_source")})
    return rows


def aggregate(rows):
    """Return (main_table, ablation_table) as lists of dicts."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["shots"], r["method"], r["lam"])].append(r)

    def stat(rs):
        out = {"n_seeds": len(rs)}
        for k in ("base_acc", "new_acc", "hm", "val_acc", "train_time_s", "device_mem_mb"):
            m, s, txt = ms([r.get(k) for r in rs])
            out[k], out[k + "_std"], out[k + "_txt"] = m, s, txt
        return out

    ablation, main = [], []
    for (ds, k, meth, lam), rs in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], str(x[0][2]), x[0][3] or -1)):
        st = stat(rs)
        if meth in ("coop", "ours"):
            ablation.append({"dataset": ds, "shots": k, "method": meth, "lam": lam, **st})
    for ds, k in sorted({(r["dataset"], r["shots"]) for r in rows}):
        for meth in ("zeroshot_clip", "linear_probe", "coop"):
            rs = [r for r in rows if r["dataset"] == ds and r["shots"] == k and r["method"] == meth]
            if rs:
                main.append({"dataset": ds, "shots": k, "method": METHOD_NAMES[meth],
                             "lam": rs[0]["lam"], **stat(rs)})
        cands = [a for a in ablation if a["dataset"] == ds and a["shots"] == k and a["method"] == "ours"]
        if cands:
            best = max(cands, key=lambda a: a["val_acc"])
            main.append({**best, "method": f"Ours (λ*={best['lam']:g}, by base-val)"})
    return main, ablation


def to_markdown(table, cols):
    head = "| " + " | ".join(c for c, _ in cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(str(fn(r)) for _, fn in cols) + " |\n" for r in table)
    return head + body


def plot(main, ablation, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    for ds in sorted({a["dataset"] for a in ablation}):
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
        for k in sorted({a["shots"] for a in ablation if a["dataset"] == ds}):
            rs = sorted([a for a in ablation if a["dataset"] == ds and a["shots"] == k], key=lambda a: a["lam"])
            lams = [a["lam"] for a in rs]
            for j, key in enumerate(("base_acc", "new_acc", "hm")):
                ax[j].errorbar(range(len(lams)), [a[key] for a in rs], yerr=[a[key + "_std"] for a in rs],
                               marker="o", capsize=3, label=f"K={k}")
                ax[j].set_xticks(range(len(lams)), [f"{l:g}" for l in lams])
                ax[j].set_xlabel("λ (consistency weight)")
                ax[j].set_title({"base_acc": "Base acc", "new_acc": "New acc", "hm": "HM"}[key])
                ax[j].grid(alpha=.3)
        ax[0].legend()
        fig.suptitle(f"{ds}: effect of consistency weight (mean ± std over seeds)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"ablation_lambda_{ds}.png"), dpi=160)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/results")
    ap.add_argument("--out", default="outputs/summary")
    a = ap.parse_args()
    rows = load(a.results)
    if not rows:
        raise SystemExit(f"no result files in {a.results}")
    os.makedirs(a.out, exist_ok=True)
    main_t, abl_t = aggregate(rows)
    cols = [("Dataset", lambda r: r["dataset"]), ("K", lambda r: r["shots"]),
            ("Method", lambda r: r["method"]), ("Base", lambda r: r["base_acc_txt"]),
            ("New", lambda r: r["new_acc_txt"]), ("HM", lambda r: r["hm_txt"]),
            ("Train time (s)", lambda r: r["train_time_s_txt"]), ("Seeds", lambda r: r["n_seeds"])]
    abl_cols = [("Dataset", lambda r: r["dataset"]), ("K", lambda r: r["shots"]),
                ("λ", lambda r: f"{r['lam']:g}"), ("Base-val", lambda r: r["val_acc_txt"]),
                ("Base", lambda r: r["base_acc_txt"]), ("New", lambda r: r["new_acc_txt"]),
                ("HM", lambda r: r["hm_txt"]), ("Seeds", lambda r: r["n_seeds"])]
    md = "## Main results\n\n" + to_markdown(main_t, cols) + "\n## λ ablation\n\n" + to_markdown(abl_t, abl_cols)
    md += f"\nSplit source(s): {sorted({str(r['split_source']) for r in rows})}\n"
    open(os.path.join(a.out, "summary.md"), "w").write(md)
    with open(os.path.join(a.out, "main_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([c for c, _ in cols])
        w.writerows([[fn(r) for _, fn in cols] for r in main_t])
    json.dump({"main": main_t, "ablation": abl_t}, open(os.path.join(a.out, "summary.json"), "w"),
              indent=2, ensure_ascii=False)
    plot(main_t, abl_t, a.out)
    print(md)


if __name__ == "__main__":
    main()
