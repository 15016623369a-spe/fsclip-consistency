"""FSCLIP V2 paired experiment runner: class-adaptive consistency regularization.

Runs paired comparisons across:
  * zero     -- frozen CLIP with hand-crafted prompts (no training, reused across seeds)
  * coop     -- prompt learning with lambda = 0
  * fixed    -- prompt learning with uniform consistency weights (lambda = lam)
  * adaptive -- prompt learning with base-train reliability weights (lambda = lam, eps)
  * shuffled -- prompt learning with independently permuted adaptive weights (seed 10000+s)
  * fusion   -- 50/50 sum of pre-softmax logits from zero and coop within each candidate space

Execution strictly separates training (which never loads or inspects test images)
from unified post-training evaluation on saved checkpoints, and supports per-seed
resumption gated by a full configuration fingerprint.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from fsclip.data import (
    TEMPLATES,
    DatasetIndex,
    harmonic_mean,
    index_fingerprint,
    load_index,
    stable_image_id,
)
from fsclip.engine import accuracy, labels_of, paths_of, predict_logits, train_prompt
from fsclip.features import FeatureStore, load_clip
from fsclip.model import PromptCLIP
from fsclip.pipeline import prepare_task
from fsclip.reliability import estimate_base_reliability, shuffle_class_weights
from fsclip.utils import (
    atomic_torch_save,
    atomic_write_json,
    atomic_write_text,
    backbone_identity,
    config_fingerprint,
    full_environment_info,
    pick_device,
    set_seed,
    setup_logger,
)

ALL_METHODS = ("zero", "coop", "fixed", "adaptive", "shuffled", "fusion")
TRAINABLE_METHODS = ("coop", "fixed", "adaptive", "shuffled")
WEIGHT_SOURCES = {
    "coop": "none",
    "fixed": "uniform",
    "adaptive": "reliability_train_base",
    "shuffled": "shuffled_train_base",
}


def get_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true",
                    help="Run an offline synthetic smoke test with a tiny random CLIP (never downloads)")
    ap.add_argument("--dataset", default="flowers102", choices=["flowers102", "pets"])
    ap.add_argument("--split", default="official", choices=["official", "zhou", "auto"])
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-views", type=int, default=8)
    ap.add_argument("--lam", type=float, default=8.0)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--n-ctx", type=int, default=4)
    ap.add_argument("--ctx-init", default="a photo of a")
    ap.add_argument("--aug-seed", type=int, default=0)
    ap.add_argument("--backbone", default="ViT-B/16", help="CLIP model name or local .pt path")
    ap.add_argument("--methods", nargs="+", default=list(ALL_METHODS), choices=list(ALL_METHODS))
    ap.add_argument("--root", default="data")
    ap.add_argument("--cache", default=None, help="V2 feature cache dir (default: cache/v2)")
    ap.add_argument("--out", default="outputs/v2/run")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--no-download", action="store_true",
                    help="Refuse to download missing datasets; fail explicitly instead")
    ap.add_argument("--overwrite", action="store_true",
                    help="Allow overwriting an output directory with a different config fingerprint")
    return ap.parse_args(argv)


def _format_csv(fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def _build_smoke_fixture(out_dir: Path) -> Tuple[DatasetIndex, Any, Any, str, str]:
    """Create deterministic offline tiny CLIP and synthetic RGB images strictly for --smoke."""
    from clip.model import CLIP
    from torchvision.transforms import ToTensor

    torch.manual_seed(17)
    clip_model = CLIP(
        embed_dim=16, image_resolution=32, vision_layers=1, vision_width=64,
        vision_patch_size=16, context_length=77, vocab_size=49408,
        transformer_width=64, transformer_heads=1, transformer_layers=1,
    ).float().eval().requires_grad_(False)

    data_root = out_dir / "_smoke_data"
    data_root.mkdir(parents=True, exist_ok=True)
    classnames = ["rose", "iris", "daisy", "lily", "tulip", "orchid", "poppy", "aster"]
    palette = [
        (220, 40, 40), (40, 60, 220), (240, 220, 40), (235, 235, 240),
        (230, 120, 30), (170, 50, 200), (200, 30, 90), (50, 180, 160),
    ]

    def make_split(split_name: str, per_class: int) -> List[Tuple[str, int]]:
        items: List[Tuple[str, int]] = []
        for cls_id, rgb in enumerate(palette):
            for j in range(per_class):
                group = "base" if cls_id < 4 else "new"
                fname = f"{split_name}_{group}_{cls_id % 4}_{j}.png"
                path = data_root / fname
                if not path.is_file():
                    arr = np.zeros((32, 32, 3), dtype=np.uint8)
                    for ch in range(3):
                        base_val = rgb[ch]
                        grad = (np.arange(32)[:, None] * (j + 1) + np.arange(32)[None, :]) % 35
                        arr[:, :, ch] = np.clip(base_val - 17 + grad, 0, 255).astype(np.uint8)
                    Image.fromarray(arr).save(path)
                items.append((str(path), cls_id))
        return items

    index = DatasetIndex(
        name="synthetic_smoke",
        classnames=classnames,
        train=make_split("train", per_class=3),
        val=make_split("val", per_class=2),
        test=make_split("test", per_class=3),
        split_source="synthetic_smoke_only",
    )
    return index, clip_model, ToTensor(), "a photo of a {}, synthetic smoke.", str(data_root)


def _validate_args(args: argparse.Namespace) -> None:
    if args.shots < 1 or args.epochs < 1 or args.batch_size < 1 or args.n_views < 1 or args.n_ctx < 1:
        raise ValueError("shots, epochs, batch_size, n_views, and n_ctx must be positive")
    if not math.isfinite(args.lam) or args.lam < 0:
        raise ValueError(f"lam must be finite and >= 0, got {args.lam!r}")
    if not math.isfinite(args.eps) or args.eps <= 0:
        raise ValueError(f"eps must be finite and > 0, got {args.eps!r}")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError(f"Duplicate seeds are not allowed: {args.seeds}")
    if len(set(args.methods)) != len(args.methods):
        raise ValueError(f"Duplicate methods are not allowed: {args.methods}")
    if "fusion" in args.methods and ("zero" not in args.methods or "coop" not in args.methods):
        raise ValueError("Method 'fusion' requires both 'zero' and 'coop' in --methods")


def _count_params(model: PromptCLIP) -> Dict[str, int]:
    trainable = sum(p.numel() for p in model.trainable_parameters())
    frozen_clip = sum(p.numel() for p in model.clip_model.parameters())
    return {"trainable_params": int(trainable), "frozen_clip_params": int(frozen_clip)}


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _load_valid_seed_state(
    state_path: Path,
    expected_fp: str,
    ckpt_dir: Path,
    trainable_methods: Sequence[str],
    seed: int,
) -> Dict[str, Any] | None:
    if not state_path.is_file():
        return None
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if state.get("status") != "complete" or state.get("config_fingerprint") != expected_fp:
        return None
    for meth in trainable_methods:
        if not (ckpt_dir / f"{meth}_seed{seed}.pt").is_file():
            return None
    return state


def main(argv: Sequence[str] | None = None) -> Dict[str, Any]:
    args = get_args(argv)
    if args.smoke:
        # Apply lightweight smoke defaults unless explicitly overridden on argv.
        raw_argv = list(argv) if argv is not None else sys.argv[1:]
        if "--shots" not in raw_argv:
            args.shots = 2
        if "--seeds" not in raw_argv:
            args.seeds = [1, 2]
        if "--epochs" not in raw_argv:
            args.epochs = 2
        if "--batch-size" not in raw_argv:
            args.batch_size = 4
        if "--n-views" not in raw_argv:
            args.n_views = 2
        if "--backbone" not in raw_argv:
            args.backbone = "tiny-smoke-clip"
        if "--num-workers" not in raw_argv:
            args.num_workers = 0

    _validate_args(args)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    state_dir = out_dir / "_state"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    log = setup_logger(str(out_dir / "train.log"), name=f"fsclip_v2_{id(args)}")
    device = pick_device(args.device)

    if args.smoke:
        index, clip_model, preprocess, template, data_root = _build_smoke_fixture(out_dir)
        clip_model = clip_model.to(device)
        dataset_name = index.name
        split_policy = "synthetic_smoke"
        cache_dir = args.cache or str(out_dir / "_smoke_cache")
    else:
        dataset_name = args.dataset
        split_policy = args.split
        data_root = args.root
        cache_dir = args.cache or "cache/v2"
        # Formal mode: load real dataset strictly without ever degrading to synthetic.
        index = load_index(dataset_name, data_root, download=not args.no_download, split=split_policy)
        clip_model, preprocess = load_clip(args.backbone, device)
        template = TEMPLATES[dataset_name]

    bb_id_info = backbone_identity(args.backbone, clip_model=clip_model)
    bb_cache_id = bb_id_info.get("weight_sha256") or bb_id_info.get("param_digest") or args.backbone
    data_fp = index_fingerprint(index, root=data_root)
    env = full_environment_info(device, backbone_info=bb_id_info)

    # Derive canonical class split lists using the dataset's exact order.
    n_base = math.ceil(len(index.classnames) / 2)
    base_classnames = list(index.classnames[:n_base])
    new_classnames = list(index.classnames[n_base:])
    trainable_methods = [m for m in args.methods if m in TRAINABLE_METHODS]

    config_core: Dict[str, Any] = {
        "protocol_version": "fsclip_v2",
        "is_smoke": bool(args.smoke),
        "dataset": dataset_name,
        "split_policy": split_policy,
        "split_source": index.split_source,
        "data_fingerprint": data_fp,
        "backbone": args.backbone,
        "backbone_id": bb_cache_id,
        "template": template,
        "base_classnames": base_classnames,
        "new_classnames": new_classnames,
        "shots": int(args.shots),
        "seeds": [int(s) for s in args.seeds],
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "n_views": int(args.n_views),
        "aug_seed": int(args.aug_seed),
        "aug_scale": [0.5, 1.0],
        "lam": float(args.lam),
        "eps": float(args.eps),
        "lr": float(args.lr),
        "momentum": float(args.momentum),
        "weight_decay": float(args.weight_decay),
        "n_ctx": int(args.n_ctx),
        "ctx_init": args.ctx_init,
        "methods": list(args.methods),
    }
    fp = config_fingerprint(config_core)

    cfg_path = out_dir / "config.json"
    if cfg_path.is_file():
        existing_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if existing_cfg.get("config_fingerprint") != fp:
            if not args.overwrite:
                raise ValueError(
                    f"Output directory {out_dir} already holds a run with a different "
                    f"config_fingerprint ({existing_cfg.get('config_fingerprint')} != {fp}). "
                    "Use a new --out directory or pass --overwrite."
                )
        elif (
            existing_cfg.get("status") == "complete"
            and all((out_dir / f).is_file() for f in (
                "predictions.csv", "class_weights.csv", "history.csv",
                "support_manifest.csv", "timings.json", "eval_summary.json",
            ))
        ):
            log.info(f"Completed run with matching config_fingerprint={fp[:12]} found in {out_dir}; skipping.")
            return json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))

    full_config = {
        **config_core,
        "config_fingerprint": fp,
        "command": " ".join(sys.argv if argv is None else ["run_adaptive.py", *argv]),
        "device": str(device),
        "cache_dir": cache_dir,
        "data_root": data_root,
        "backbone_identity": bb_id_info,
        "n_train_pool": len(index.train),
        "n_val_pool": len(index.val),
        "n_test_total": len(index.test),
        "status": "training",
    }
    atomic_write_json(full_config, str(cfg_path))
    atomic_write_json(env, str(out_dir / "environment.json"))

    log.info("=" * 76)
    log.info(f"FSCLIP V2 | dataset={dataset_name} split={index.split_source} K={args.shots} "
             f"seeds={args.seeds} lam={args.lam:g} eps={args.eps:g} smoke={args.smoke}")
    log.info(f"config_fingerprint={fp} | device={device}")
    log.info(f"methods={args.methods}")

    # =========================================================================
    # STAGE 1: TRAINING & FREEZING CONFIGURATION (NO TEST IMAGES LOADED/READ)
    # =========================================================================
    all_support_rows: List[Dict[str, Any]] = []
    all_weight_rows: List[Dict[str, Any]] = []
    all_history_rows: List[Dict[str, Any]] = []
    train_timings: Dict[str, Any] = {
        "feature_encoding_train_val": [],
        "weight_estimation": [],
        "training": [],
    }
    param_counts: Dict[str, int] | None = None

    for seed in args.seeds:
        state_path = state_dir / f"train_seed{seed}.json"
        cached_state = _load_valid_seed_state(state_path, fp, ckpt_dir, trainable_methods, seed)
        if cached_state is not None:
            log.info(f"[seed {seed}] Resuming from verified completed training state.")
            all_support_rows.extend(cached_state["support_rows"])
            all_weight_rows.extend(cached_state["weight_rows"])
            all_history_rows.extend(cached_state["history_rows"])
            train_timings["feature_encoding_train_val"].extend(cached_state["encode_stats"])
            train_timings["weight_estimation"].append(cached_state["weight_timing"])
            train_timings["training"].extend(cached_state["training_timings"])
            if param_counts is None and "param_counts" in cached_state:
                param_counts = cached_state["param_counts"]
            continue

        log.info("-" * 76)
        log.info(f"[seed {seed}] Stage 1: Preparing base train/val features (test set untouched)")
        tf = prepare_task(
            dataset=dataset_name,
            shots=args.shots,
            seed=seed,
            root=data_root,
            cache_dir=cache_dir,
            backbone=args.backbone,
            clip_model=clip_model,
            preprocess=preprocess,
            device=device,
            n_views=args.n_views,
            num_workers=args.num_workers,
            logger=log,
            index=index,
            split=split_policy,
            strict_shots=True,
            strict_v2=True,
            aug_seed=args.aug_seed,
            backbone_id=bb_cache_id,
            load_test=False,
        )
        task = tf.task
        seed_support_rows: List[Dict[str, Any]] = []
        for split_tag, items in (("train_base", task.train_base), ("val_base", task.val_base)):
            for p, y in items:
                seed_support_rows.append({
                    "seed": seed,
                    "split": split_tag,
                    "image_id": stable_image_id(p, data_root),
                    "label": int(y),
                    "classname": task.base_classnames[y],
                })

        seed_encode_stats = [
            {"seed": seed, "stage": "train_base", **tf.cache_stats["train"]},
            {"seed": seed, "stage": "val_base", **tf.cache_stats["val"]},
        ]

        # Estimate base-class reliability strictly under torch.no_grad() on base train features only.
        anchor_model = PromptCLIP(clip_model, template, args.n_ctx, args.ctx_init)
        if param_counts is None:
            param_counts = _count_params(anchor_model)
        t_w0 = time.perf_counter()
        with torch.no_grad():
            anchors_base = anchor_model.frozen_text_features(task.base_classnames)
            rel_est = estimate_base_reliability(tf.train, tf.train_y, anchors_base, eps=args.eps)
            shuf_est = shuffle_class_weights(rel_est.weights, seed=seed)
        weight_time_s = time.perf_counter() - t_w0
        log.info(
            f"[seed {seed}] Reliability estimated in {weight_time_s:.4f}s | "
            f"mean_r={rel_est.reliability.mean().item():.4f} "
            f"low(<0.5)={(rel_est.reliability < 0.5).sum().item()}/{len(task.base_classnames)} "
            f"w_min={rel_est.weights.min().item():.4f} w_max={rel_est.weights.max().item():.4f} "
            f"all_equal={rel_est.all_weights_equal}"
        )

        seed_weight_rows: List[Dict[str, Any]] = []
        for c, cname in enumerate(task.base_classnames):
            src_c = shuf_est.permutation[c]
            w_adap = float(rel_est.weights[c].item())
            w_shuf = float(shuf_est.weights[c].item())
            seed_weight_rows.append({
                "seed": seed,
                "label": c,
                "classname": cname,
                "n_images": int(rel_est.counts[c].item()),
                "n_hits": int(rel_est.hits[c].item()),
                "reliability": float(rel_est.reliability[c].item()),
                "raw_weight": float(rel_est.raw_weights[c].item()),
                "adaptive_weight": w_adap,
                "adaptive_lambda": float(args.lam * w_adap),
                "shuffled_weight": w_shuf,
                "shuffled_lambda": float(args.lam * w_shuf),
                "shuffle_source_label": int(src_c),
                "shuffle_source_classname": task.base_classnames[src_c],
                "shuffle_seed": int(shuf_est.shuffle_seed),
                "all_weights_equal": bool(rel_est.all_weights_equal),
            })

        # Train each prompt method under identical seed, initialization, batches, and views.
        seed_history_rows: List[Dict[str, Any]] = []
        seed_training_timings: List[Dict[str, Any]] = []
        for meth in trainable_methods:
            method_lam = 0.0 if meth == "coop" else float(args.lam)
            method_weights: torch.Tensor | None
            if meth in ("coop", "fixed"):
                method_weights = None
            elif meth == "adaptive":
                method_weights = rel_est.weights
            elif meth == "shuffled":
                method_weights = shuf_est.weights
            else:
                raise ValueError(f"Unsupported trainable method {meth!r}")

            set_seed(seed)
            model = PromptCLIP(clip_model, template, args.n_ctx, args.ctx_init)
            log.info(f"[seed {seed} | {meth}] training {args.epochs} epochs (lam={method_lam:g}, "
                     f"weight_source={WEIGHT_SOURCES[meth]})")
            st = train_prompt(
                model=model,
                train_feats=tf.train,
                train_labels=tf.train_y,
                classnames=task.base_classnames,
                lam=method_lam,
                epochs=args.epochs,
                device=device,
                lr=args.lr,
                batch_size=args.batch_size,
                momentum=args.momentum,
                weight_decay=args.weight_decay,
                logger=log,
                log_every=max(1, args.epochs // 6),
                val=(tf.val, tf.val_y),
                class_weights=method_weights,
            )
            for h in st["history"]:
                seed_history_rows.append({
                    "seed": seed,
                    "method": meth,
                    "epoch": int(h["epoch"]),
                    "lr": float(h["lr"]),
                    "loss": float(h["loss"]),
                    "ce": float(h["ce"]),
                    "weighted_cons": float(h["weighted_cons"]),
                    "unweighted_cons": float(h["unweighted_cons"]),
                    "train_acc": float(h["acc"]),
                    "val_acc": "" if "val_acc" not in h else float(h["val_acc"]),
                })
            seed_training_timings.append({
                "seed": seed,
                "method": meth,
                "lam": method_lam,
                "weight_source": WEIGHT_SOURCES[meth],
                "steps": int(st["steps"]),
                "train_time_s": float(st["train_time_s"]),
                "device_mem_mb": st["device_mem_mb"],
                "peak_rss_mb": st["peak_rss_mb"],
            })

            ckpt_payload = {
                "ctx": model.prompt_learner.ctx.detach().cpu(),
                "n_ctx": int(args.n_ctx),
                "ctx_init": args.ctx_init,
                "template": template,
                "backbone": args.backbone,
                "dataset": dataset_name,
                "shots": int(args.shots),
                "seed": int(seed),
                "lam": float(method_lam),
                "base_classnames": list(task.base_classnames),
                "new_classnames": list(task.new_classnames),
                # V2 metadata fields
                "method": meth,
                "eps": float(args.eps),
                "split_source": index.split_source,
                "weight_source": WEIGHT_SOURCES[meth],
                "config_fingerprint": fp,
                "config_summary": {
                    "epochs": int(args.epochs),
                    "batch_size": int(args.batch_size),
                    "n_views": int(args.n_views),
                    "lr": float(args.lr),
                    "is_smoke": bool(args.smoke),
                },
            }
            atomic_torch_save(ckpt_payload, str(ckpt_dir / f"{meth}_seed{seed}.pt"))

        seed_state = {
            "status": "complete",
            "config_fingerprint": fp,
            "seed": seed,
            "param_counts": param_counts,
            "support_rows": seed_support_rows,
            "weight_rows": seed_weight_rows,
            "history_rows": seed_history_rows,
            "encode_stats": seed_encode_stats,
            "weight_timing": {
                "seed": seed,
                "weight_time_s": float(weight_time_s),
                "all_weights_equal": bool(rel_est.all_weights_equal),
            },
            "training_timings": seed_training_timings,
        }
        atomic_write_json(seed_state, str(state_path))

        all_support_rows.extend(seed_support_rows)
        all_weight_rows.extend(seed_weight_rows)
        all_history_rows.extend(seed_history_rows)
        train_timings["feature_encoding_train_val"].extend(seed_encode_stats)
        train_timings["weight_estimation"].append(seed_state["weight_timing"])
        train_timings["training"].extend(seed_training_timings)

    # Freeze and persist all training artifacts before unified test evaluation.
    atomic_write_text(
        _format_csv(["seed", "split", "image_id", "label", "classname"], all_support_rows),
        str(out_dir / "support_manifest.csv"),
    )
    atomic_write_text(
        _format_csv([
            "seed", "label", "classname", "n_images", "n_hits", "reliability",
            "raw_weight", "adaptive_weight", "adaptive_lambda", "shuffled_weight",
            "shuffled_lambda", "shuffle_source_label", "shuffle_source_classname",
            "shuffle_seed", "all_weights_equal",
        ], all_weight_rows),
        str(out_dir / "class_weights.csv"),
    )
    atomic_write_text(
        _format_csv([
            "seed", "method", "epoch", "lr", "loss", "ce",
            "weighted_cons", "unweighted_cons", "train_acc", "val_acc",
        ], all_history_rows),
        str(out_dir / "history.csv"),
    )
    full_config["training_complete"] = True
    full_config["status"] = "evaluating"
    atomic_write_json(full_config, str(cfg_path))

    # =========================================================================
    # STAGE 2: UNIFIED EVALUATION ON FROZEN CHECKPOINTS
    # =========================================================================
    log.info("=" * 76)
    log.info("Stage 2: Unified test evaluation on frozen checkpoints")
    from fsclip.data import build_task

    ref_task = build_task(index, args.shots, args.seeds[0], strict_shots=True)
    ev_store = FeatureStore(
        cache_dir, dataset_name, args.backbone, "eval", 1,
        strict_v2=True, aug_seed=args.aug_seed, backbone_id=bb_cache_id, data_root=data_root,
    )
    eval_kw = dict(model=clip_model, preprocess=preprocess, device=device,
                   num_workers=args.num_workers, logger=log)
    test_base_feats = ev_store.get(paths_of(ref_task.test_base), **eval_kw)
    test_base_stats = {"stage": "test_base", **ev_store.last_stats}
    test_new_feats = ev_store.get(paths_of(ref_task.test_new), **eval_kw)
    test_new_stats = {"stage": "test_new", **ev_store.last_stats}

    test_base_ids = [stable_image_id(p, data_root) for p, _ in ref_task.test_base]
    test_new_ids = [stable_image_id(p, data_root) for p, _ in ref_task.test_new]
    test_base_y = labels_of(ref_task.test_base)
    test_new_y = labels_of(ref_task.test_new)

    eval_model = PromptCLIP(clip_model, template, args.n_ctx, args.ctx_init)
    if param_counts is None:
        param_counts = _count_params(eval_model)

    # Zero-shot CLIP is computed once and reused deterministically across seeds.
    zero_logits_base: torch.Tensor | None = None
    zero_logits_new: torch.Tensor | None = None
    zero_infer_time_s: float = 0.0
    if "zero" in args.methods or "fusion" in args.methods:
        _sync_device(device)
        t_z0 = time.perf_counter()
        with torch.no_grad():
            zb = eval_model.frozen_text_features(base_classnames)
            zn = eval_model.frozen_text_features(new_classnames)
            zero_logits_base = predict_logits(eval_model, test_base_feats, zb)
            zero_logits_new = predict_logits(eval_model, test_new_feats, zn)
        _sync_device(device)
        zero_infer_time_s = time.perf_counter() - t_z0

    prediction_rows: List[Dict[str, Any]] = []
    eval_summary_rows: List[Dict[str, Any]] = []
    inference_timings: List[Dict[str, Any]] = []

    def record_method_eval(
        seed: int,
        method: str,
        logits_b: torch.Tensor,
        logits_n: torch.Tensor,
        infer_time_s: float,
        reused_zero: bool = False,
    ) -> None:
        preds_b = logits_b.argmax(dim=-1)
        preds_n = logits_n.argmax(dim=-1)
        hits_b = int((preds_b == test_base_y).sum().item())
        hits_n = int((preds_n == test_new_y).sum().item())
        acc_b = 100.0 * hits_b / len(test_base_y)
        acc_n = 100.0 * hits_n / len(test_new_y)
        hm = harmonic_mean(acc_b, acc_n)
        log.info(f"[eval seed {seed} | {method:<8}] Base {acc_b:6.2f}% ({hits_b}/{len(test_base_y)}) | "
                 f"New {acc_n:6.2f}% ({hits_n}/{len(test_new_y)}) | HM {hm:6.2f}%")
        eval_summary_rows.append({
            "seed": int(seed),
            "method": method,
            "n_base": len(test_base_y),
            "hits_base": hits_b,
            "base_acc": acc_b,
            "n_new": len(test_new_y),
            "hits_new": hits_n,
            "new_acc": acc_n,
            "hm": hm,
        })
        inference_timings.append({
            "seed": int(seed),
            "method": method,
            "infer_time_s": float(infer_time_s),
            "reused_deterministic_zero": bool(reused_zero),
        })
        for img_id, yt, yp in zip(test_base_ids, test_base_y.tolist(), preds_b.tolist()):
            prediction_rows.append({
                "seed": seed,
                "method": method,
                "split": "base",
                "image_id": img_id,
                "truth_label": yt,
                "truth_name": base_classnames[yt],
                "pred_label": yp,
                "pred_name": base_classnames[yp],
                "correct": int(yp == yt),
            })
        for img_id, yt, yp in zip(test_new_ids, test_new_y.tolist(), preds_n.tolist()):
            prediction_rows.append({
                "seed": seed,
                "method": method,
                "split": "new",
                "image_id": img_id,
                "truth_label": yt,
                "truth_name": new_classnames[yt],
                "pred_label": yp,
                "pred_name": new_classnames[yp],
                "correct": int(yp == yt),
            })

    for seed in args.seeds:
        seed_logits: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        if "zero" in args.methods:
            assert zero_logits_base is not None and zero_logits_new is not None
            record_method_eval(
                seed, "zero", zero_logits_base, zero_logits_new,
                infer_time_s=zero_infer_time_s if seed == args.seeds[0] else 0.0,
                reused_zero=(seed != args.seeds[0]),
            )

        for meth in trainable_methods:
            ckpt = torch.load(ckpt_dir / f"{meth}_seed{seed}.pt", map_location="cpu", weights_only=True)
            if ckpt.get("config_fingerprint") != fp:
                raise ValueError(f"Checkpoint fingerprint mismatch for {meth} seed {seed}")
            _sync_device(device)
            t_i0 = time.perf_counter()
            with torch.no_grad():
                eval_model.prompt_learner.ctx.copy_(ckpt["ctx"].to(device))
                tb = eval_model.learned_text_features(base_classnames)
                tn = eval_model.learned_text_features(new_classnames)
                lb = predict_logits(eval_model, test_base_feats, tb)
                ln = predict_logits(eval_model, test_new_feats, tn)
            _sync_device(device)
            infer_s = time.perf_counter() - t_i0
            seed_logits[meth] = (lb, ln)
            record_method_eval(seed, meth, lb, ln, infer_time_s=infer_s)

        if "fusion" in args.methods:
            assert zero_logits_base is not None and zero_logits_new is not None
            coop_lb, coop_ln = seed_logits["coop"]
            t_f0 = time.perf_counter()
            fus_lb = 0.5 * zero_logits_base + 0.5 * coop_lb
            fus_ln = 0.5 * zero_logits_new + 0.5 * coop_ln
            fus_s = time.perf_counter() - t_f0
            record_method_eval(seed, "fusion", fus_lb, fus_ln, infer_time_s=fus_s)

    atomic_write_text(
        _format_csv([
            "seed", "method", "split", "image_id",
            "truth_label", "truth_name", "pred_label", "pred_name", "correct",
        ], prediction_rows),
        str(out_dir / "predictions.csv"),
    )

    timings_payload = {
        "config_fingerprint": fp,
        "parameters": param_counts,
        "feature_encoding": {
            "train_val": train_timings["feature_encoding_train_val"],
            "test": [test_base_stats, test_new_stats],
        },
        "weight_estimation": train_timings["weight_estimation"],
        "training": train_timings["training"],
        "inference": inference_timings,
        "zero_shot_note": (
            "Zero-shot CLIP is deterministic and evaluated once; the same predictions "
            "are paired with each seed and must not be interpreted as independent trainings."
        ),
    }
    atomic_write_json(timings_payload, str(out_dir / "timings.json"))

    eval_summary = {
        "config_fingerprint": fp,
        "n_test_base": len(test_base_y),
        "n_test_new": len(test_new_y),
        "records": eval_summary_rows,
    }
    atomic_write_json(eval_summary, str(out_dir / "eval_summary.json"))

    full_config["status"] = "complete"
    full_config["n_test_base"] = len(test_base_y)
    full_config["n_test_new"] = len(test_new_y)
    atomic_write_json(full_config, str(cfg_path))
    log.info(f"Completed FSCLIP V2 run -> {out_dir}")
    return eval_summary


if __name__ == "__main__":
    main()
