"""End-to-end demo for the stage report.

  1. load CLIP ViT-B/16 and the Flowers102 base-to-new few-shot task
  2. zero-shot CLIP on base / new classes
  3. train the text prompt without (CoOp, λ=0) and with the consistency loss (λ>0)
  4. report Base / New / HM, train time, memory
  5. live inference on unseen *new-class* test images (encoded on the spot),
     saved as a figure with zero-shot vs. ours predictions

Everything (log, results.json, figure, learned prompt) goes to outputs/demo/<timestamp>/.

  python demo.py                              # Flowers102, K=4, seed 1, λ=8, 30 epochs
  python demo.py --dataset pets --shots 8 --lam 4 --epochs 50
"""
from __future__ import annotations

import argparse
import os
import random

import torch
from PIL import Image

from fsclip.data import TEMPLATES, harmonic_mean, load_index
from fsclip.engine import accuracy, predict_topk, train_prompt
from fsclip.features import load_clip
from fsclip.model import PromptCLIP
from fsclip.pipeline import prepare_task
from fsclip.utils import env_info, now_str, pick_device, save_json, set_seed, setup_logger


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="flowers102", choices=["flowers102", "pets"])
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lam", type=float, default=8.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-views", type=int, default=8)
    ap.add_argument("--n-show", type=int, default=8)
    ap.add_argument("--backbone", default="ViT-B/16")
    ap.add_argument("--root", default="data")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="outputs/demo")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int, default=2)
    return ap.parse_args()


def banner(log, text):
    log.info("")
    log.info("#" * 70)
    log.info(f"# {text}")
    log.info("#" * 70)


def draw(samples, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(samples)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.9 * rows))
    axes = [axes] if n == 1 else list(getattr(axes, "flat", axes))
    for ax, s in zip(axes, samples):
        with Image.open(s["path"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_axis_off()
        zs_ok, our_ok = s["zs_top1"] == s["gt"], s["ours_top1"] == s["gt"]
        ax.set_title(f"GT: {s['gt']}", fontsize=9, fontweight="bold")
        ax.text(0.5, -0.06, f"zero-shot: {s['zs_top1']} ({s['zs_p']:.0%}) {'✓' if zs_ok else '✗'}",
                transform=ax.transAxes, ha="center", va="top", fontsize=8,
                color="green" if zs_ok else "red")
        ax.text(0.5, -0.15, f"ours: {s['ours_top1']} ({s['ours_p']:.0%}) {'✓' if our_ok else '✗'}",
                transform=ax.transAxes, ha="center", va="top", fontsize=8,
                color="green" if our_ok else "red")
    for ax in axes[n:]:
        ax.set_axis_off()
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.55, top=0.92)  # room for the two prediction lines under each image
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    a = get_args()
    if a.lam <= 0 or a.n_show < 1 or min(a.epochs, a.shots, a.n_views) < 1:
        raise ValueError("Demo requires positive lambda, shots, views, samples and epochs")
    out = os.path.join(a.out, now_str())
    os.makedirs(out, exist_ok=True)
    log = setup_logger(os.path.join(out, "demo.log"))
    device = pick_device(a.device)
    env = env_info(device)
    banner(log, "Step 0  environment")
    for k, v in env.items():
        log.info(f"{k:>10}: {v}")
    log.info(f"      args: {vars(a)}")

    banner(log, f"Step 1  load CLIP {a.backbone} + {a.dataset} base-to-new task (K={a.shots}, seed={a.seed})")
    set_seed(a.seed)
    clip_model, preprocess = load_clip(a.backbone, device)
    index = load_index(a.dataset, a.root)
    tf = prepare_task(a.dataset, a.shots, a.seed, a.root, a.cache, a.backbone, clip_model,
                      preprocess, device, a.n_views, a.num_workers, log, index)
    t = tf.task
    template = TEMPLATES[a.dataset]
    log.info(f"base classes (first 5): {t.base_classnames[:5]}")
    log.info(f"new  classes (first 5): {t.new_classnames[:5]}  <- never seen in training")

    rows = []
    banner(log, "Step 2  zero-shot CLIP")
    zs = PromptCLIP(clip_model, template)
    zb, zn = zs.frozen_text_features(t.base_classnames), zs.frozen_text_features(t.new_classnames)
    b, n = accuracy(zs, tf.test_base, tf.test_base_y, zb), accuracy(zs, tf.test_new, tf.test_new_y, zn)
    rows.append(dict(method="Zero-shot CLIP", lam=None, base_acc=b, new_acc=n, hm=harmonic_mean(b, n),
                     train_time_s=0.0, device_mem_mb=None))
    log.info(f"zero-shot: base {b:.2f} | new {n:.2f} | HM {harmonic_mean(b, n):.2f}")

    models = {}
    for lam, name in ((0.0, "CoOp (λ=0)"), (a.lam, f"Ours (λ={a.lam:g})")):
        banner(log, f"Step 3  train text prompt: {name}, {a.epochs} epochs")
        set_seed(a.seed)
        m = PromptCLIP(clip_model, template)
        st = train_prompt(m, tf.train, tf.train_y, t.base_classnames, lam, a.epochs, device,
                          logger=log, log_every=max(1, a.epochs // 6), val=(tf.val, tf.val_y))
        with torch.no_grad():
            tb, tn = m.learned_text_features(t.base_classnames), m.learned_text_features(t.new_classnames)
        b, n = accuracy(m, tf.test_base, tf.test_base_y, tb), accuracy(m, tf.test_new, tf.test_new_y, tn)
        rows.append(dict(method=name, lam=lam, base_acc=b, new_acc=n, hm=harmonic_mean(b, n),
                         train_time_s=st["train_time_s"], device_mem_mb=st["device_mem_mb"],
                         peak_rss_mb=st["peak_rss_mb"], steps=st["steps"]))
        log.info(f"{name}: base {b:.2f} | new {n:.2f} | HM {harmonic_mean(b, n):.2f} | "
                 f"{st['train_time_s']:.1f}s, {st['steps']} steps")
        models[lam] = (m, tn)
        torch.save({"ctx": m.prompt_learner.ctx.detach().cpu(), "n_ctx": 4, "ctx_init": "a photo of a",
                    "template": template, "backbone": a.backbone, "dataset": a.dataset,
                    "shots": a.shots, "seed": a.seed, "lam": lam,
                    "base_classnames": t.base_classnames, "new_classnames": t.new_classnames},
                   os.path.join(out, f"prompt_lam{lam:g}.pt"))

    banner(log, f"Step 4  results ({a.dataset}, K={a.shots}, seed={a.seed}; test base {len(t.test_base)} / new {len(t.test_new)} imgs)")
    log.info(f"{'method':<16}{'base':>8}{'new':>8}{'HM':>8}{'train s':>10}{'dev MB':>10}")
    for r in rows:
        mem = f"{r['device_mem_mb']:.0f}" if r.get("device_mem_mb") else "-"
        log.info(f"{r['method']:<16}{r['base_acc']:8.2f}{r['new_acc']:8.2f}{r['hm']:8.2f}"
                 f"{r['train_time_s']:10.1f}{mem:>10}")

    banner(log, f"Step 5  live inference on {a.n_show} unseen NEW-class test images")
    rng = random.Random(a.seed)
    picks = rng.sample(t.test_new, min(a.n_show, len(t.test_new)))
    ours, tn_ours = models[a.lam]
    samples = []
    with torch.no_grad():
        x = torch.stack([preprocess(Image.open(p).convert("RGB")) for p, _ in picks]).to(device)
        f = clip_model.encode_image(x).float()
        f = f / f.norm(dim=-1, keepdim=True)
        zp, zi = predict_topk(zs, f, zn, 3)
        op, oi = predict_topk(ours, f, tn_ours, 3)
    for j, (p, y) in enumerate(picks):
        s = dict(path=p, gt=t.new_classnames[y],
                 zs_top1=t.new_classnames[zi[j, 0]], zs_p=float(zp[j, 0]),
                 ours_top1=t.new_classnames[oi[j, 0]], ours_p=float(op[j, 0]),
                 ours_top3=[(t.new_classnames[oi[j, q]], round(float(op[j, q]), 3)) for q in range(oi.shape[1])])
        samples.append(s)
        log.info(f"{os.path.basename(p)} | GT={s['gt']:<24} | zero-shot={s['zs_top1']:<24} | "
                 f"ours={s['ours_top1']:<24} top3={s['ours_top3']}")
    fig_path = os.path.join(out, "predictions_new_classes.png")
    draw(samples, fig_path, f"{a.dataset}: unseen new classes, K={a.shots} (green = correct)")

    save_json({"dataset": a.dataset, "shots": a.shots, "seed": a.seed, "epochs": a.epochs,
               "split_source": t.split_source, "n_test_base": len(t.test_base),
               "n_test_new": len(t.test_new), "env": env, "args": vars(a), "rows": rows,
               "samples": samples}, os.path.join(out, "results.json"))
    banner(log, "done")
    log.info(f"log      : {os.path.join(out, 'demo.log')}")
    log.info(f"results  : {os.path.join(out, 'results.json')}")
    log.info(f"figure   : {fig_path}")


if __name__ == "__main__":
    main()
