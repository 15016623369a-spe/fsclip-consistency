"""Glue: dataset index -> base-to-new few-shot task -> cached CLIP features."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import torch

from .data import Base2NewTask, build_task, load_index
from .engine import labels_of, paths_of
from .features import FeatureStore


@dataclass
class TaskFeatures:
    task: Base2NewTask
    train: torch.Tensor      # [N, V, D]
    train_y: torch.Tensor
    val: torch.Tensor        # [M, D]
    val_y: torch.Tensor
    test_base: torch.Tensor
    test_base_y: torch.Tensor
    test_new: torch.Tensor
    test_new_y: torch.Tensor
    cache_stats: Dict[str, Any] = field(default_factory=dict)


def prepare_task(
    dataset: str,
    shots: int,
    seed: int,
    root: str,
    cache_dir: str,
    backbone: str,
    clip_model,
    preprocess,
    device,
    n_views: int = 8,
    num_workers: int = 2,
    logger=None,
    index=None,
    split: str = "auto",
    strict_shots: bool = False,
    strict_v2: bool = False,
    aug_seed: int | None = None,
    backbone_id: str | None = None,
    load_test: bool = True,
) -> TaskFeatures:
    """Build task and extract/load cached CLIP features.

    When ``load_test=False``, test tensors are empty placeholders so training
    phases never even read or encode test images until unified evaluation.
    """
    index = index or load_index(dataset, root, split=split)
    if logger:
        logger.info(index.summary())
    task = build_task(index, shots, seed, strict_shots=strict_shots)
    if logger:
        logger.info(task.summary())
    store_kw = dict(
        strict_v2=strict_v2,
        aug_seed=aug_seed,
        backbone_id=backbone_id,
        data_root=root if strict_v2 else None,
    )
    ev = FeatureStore(cache_dir, dataset, backbone, "eval", 1, **store_kw)
    tr = FeatureStore(cache_dir, dataset, backbone, "train", n_views, **store_kw)
    kw = dict(model=clip_model, preprocess=preprocess, device=device,
              num_workers=num_workers, logger=logger)
    train_f = tr.get(paths_of(task.train_base), **kw)
    stats: Dict[str, Any] = {"train": dict(tr.last_stats)}
    val_f = ev.get(paths_of(task.val_base), **kw)
    stats["val"] = dict(ev.last_stats)
    if load_test:
        test_b_f = ev.get(paths_of(task.test_base), **kw)
        stats["test_base"] = dict(ev.last_stats)
        test_n_f = ev.get(paths_of(task.test_new), **kw)
        stats["test_new"] = dict(ev.last_stats)
    else:
        feat_dim = train_f.shape[-1]
        test_b_f = torch.empty(0, feat_dim)
        test_n_f = torch.empty(0, feat_dim)
    return TaskFeatures(
        task=task,
        train=train_f,
        train_y=labels_of(task.train_base),
        val=val_f,
        val_y=labels_of(task.val_base),
        test_base=test_b_f,
        test_base_y=labels_of(task.test_base),
        test_new=test_n_f,
        test_new_y=labels_of(task.test_new),
        cache_stats=stats,
    )
