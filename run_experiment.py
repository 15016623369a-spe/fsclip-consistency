"""Run the base-to-new few-shot study for one dataset and one shot count.

For every seed it evaluates
  * zero-shot CLIP (hand-crafted prompt)               -> base / new / HM
  * linear probe on frozen features (base classes only) -> base
  * prompt learning with consistency weight lambda      -> base / new / HM
    (lambda = 0 is CoOp, i.e. the unconstrained baseline)

Results: <out>/results/<dataset>_K<shots>_seed<seed>.json
Logs:    <out>/logs/<dataset>_K<shots>_<timestamp>.log
Prompts: <out>/ckpt/<dataset>_K<shots>_seed<seed>_lam<lambda>.pt

Example:
  python run_experiment.py --dataset flowers102 --shots 4 --seeds 1 2 3 --lambdas 0 1 4 8
"""
from __future__ import annotations

import argparse
import os

import torch

from fsclip.data import TEMPLATES, harmonic_mean, load_index
from fsclip.engine import DEFAULT_EPOCHS, accuracy, linear_probe, train_prompt
from fsclip.features import load_clip
from fsclip.model import PromptCLIP
from fsclip.pipeline import prepare_task
from fsclip.utils import env_info, now_str, pick_device, save_json, set_seed, setup_logger


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["flowers102", "pets"])
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 1.0, 4.0, 8.0])
    ap.add_argument("--epochs", type=int, default=None, help="default: 50 (K=1) / 100 (K>=2)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-ctx", type=int, default=4)
    ap.add_argument("--ctx-init", default="a photo of a")
    ap.add_argument("--n-views", type=int, default=8, help="cached augmented views per train image")
    ap.add_argument("--backbone", default="ViT-B/16", help="CLIP name or local .pt path")
    ap.add_argument("--root", default="data")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--skip-linear", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    if args.epochs is not None and args.epochs < 1:
        raise ValueError("epochs must be positive")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.lambdas)) != len(args.lambdas):
        raise ValueError("Duplicate seeds or lambdas would overwrite experiments")
    epochs = args.epochs or DEFAULT_EPOCHS.get(args.shots, 100)
    stamp = now_str()
    log = setup_logger(os.path.join(args.out, "logs", f"{args.dataset}_K{args.shots}_{stamp}.log"))
    device = pick_device(args.device)
    env = env_info(device)
    log.info(f"ENV {env}")
    log.info(f"ARGS {vars(args)} | epochs={epochs}")

    clip_model, preprocess = load_clip(args.backbone, device)
    index = load_index(args.dataset, args.root)
    template = TEMPLATES[args.dataset]

    for seed in args.seeds:
        log.info("=" * 80)
        set_seed(seed)
        tf = prepare_task(args.dataset, args.shots, seed, args.root, args.cache, args.backbone,
                          clip_model, preprocess, device, args.n_views, args.num_workers, log, index)
        t = tf.task
        records = []

        # ---- zero-shot CLIP --------------------------------------------------
        zs = PromptCLIP(clip_model, template, args.n_ctx, args.ctx_init)
        fb, fn = zs.frozen_text_features(t.base_classnames), zs.frozen_text_features(t.new_classnames)
        b = accuracy(zs, tf.test_base, tf.test_base_y, fb)
        n = accuracy(zs, tf.test_new, tf.test_new_y, fn)
        v = accuracy(zs, tf.val, tf.val_y, fb)
        records.append(dict(method="zeroshot_clip", lam=None, base_acc=b, new_acc=n,
                            hm=harmonic_mean(b, n), val_acc=v, train_time_s=0.0))
        log.info(f"[zero-shot CLIP] base {b:.2f} | new {n:.2f} | HM {harmonic_mean(b, n):.2f}")

        # ---- linear probe (base only) ---------------------------------------
        if not args.skip_linear:
            lp = linear_probe(tf.train, tf.train_y, tf.val, tf.val_y, tf.test_base,
                              tf.test_base_y, seed=seed)
            records.append(dict(method="linear_probe", lam=None, base_acc=lp["base_acc"],
                                new_acc=None, hm=None, val_acc=lp["val_acc"], C=lp["C"],
                                train_time_s=lp["train_time_s"]))
            log.info(f"[linear probe]   base {lp['base_acc']:.2f} (C={lp['C']}, val {lp['val_acc']:.1f}) "
                     f"| new: n/a (cannot classify unseen classes)")

        # ---- prompt learning, lambda sweep ----------------------------------
        for lam in args.lambdas:
            set_seed(seed)
            name = "coop" if lam == 0 else "ours"
            log.info(f"[{name} lambda={lam:g}] training {epochs} epochs on {len(t.train_base)} images "
                     f"x {args.n_views} views, {len(t.base_classnames)} base classes")
            m = PromptCLIP(clip_model, template, args.n_ctx, args.ctx_init)
            st = train_prompt(m, tf.train, tf.train_y, t.base_classnames, lam, epochs, device,
                              lr=args.lr, batch_size=args.batch_size, logger=log,
                              log_every=max(1, epochs // 5), val=(tf.val, tf.val_y))
            with torch.no_grad():
                tb = m.learned_text_features(t.base_classnames)
                tn = m.learned_text_features(t.new_classnames)
            b = accuracy(m, tf.test_base, tf.test_base_y, tb)
            n = accuracy(m, tf.test_new, tf.test_new_y, tn)
            v = accuracy(m, tf.val, tf.val_y, tb)
            rec = dict(method=name, lam=lam, base_acc=b, new_acc=n, hm=harmonic_mean(b, n),
                       val_acc=v, epochs=epochs, steps=st["steps"],
                       train_time_s=st["train_time_s"], device_mem_mb=st["device_mem_mb"],
                       peak_rss_mb=st["peak_rss_mb"], final_loss=st["history"][-1])
            records.append(rec)
            log.info(f"[{name} lambda={lam:g}] base {b:.2f} | new {n:.2f} | HM {rec['hm']:.2f} | "
                     f"val {v:.1f} | {st['train_time_s']:.1f}s | dev-mem {st['device_mem_mb']} MB")
            ck = os.path.join(args.out, "ckpt", f"{args.dataset}_K{args.shots}_seed{seed}_lam{lam:g}.pt")
            os.makedirs(os.path.dirname(ck), exist_ok=True)
            torch.save({"ctx": m.prompt_learner.ctx.detach().cpu(), "n_ctx": args.n_ctx,
                        "ctx_init": args.ctx_init, "template": template, "backbone": args.backbone,
                        "dataset": args.dataset, "shots": args.shots, "seed": seed, "lam": lam,
                        "base_classnames": t.base_classnames, "new_classnames": t.new_classnames}, ck)

        save_json({"dataset": args.dataset, "shots": args.shots, "seed": seed,
                   "split_source": t.split_source, "n_base": len(t.base_classnames),
                   "n_new": len(t.new_classnames), "n_train": len(t.train_base),
                   "n_val": len(t.val_base), "n_test_base": len(t.test_base),
                   "n_test_new": len(t.test_new), "env": env, "args": vars(args),
                   "records": records},
                  os.path.join(args.out, "results", f"{args.dataset}_K{args.shots}_seed{seed}.json"))
    log.info("done.")


if __name__ == "__main__":
    main()
