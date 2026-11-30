"""Glue: dataset index -> base-to-new few-shot task -> cached CLIP features."""
from __future__ import annotations

from dataclasses import dataclass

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


def prepare_task(dataset: str, shots: int, seed: int, root: str, cache_dir: str,
                 backbone: str, clip_model, preprocess, device, n_views: int = 8,
                 num_workers: int = 2, logger=None, index=None) -> TaskFeatures:
    index = index or load_index(dataset, root)
    if logger:
        logger.info(index.summary())
    task = build_task(index, shots, seed)
    if logger:
        logger.info(task.summary())
    ev = FeatureStore(cache_dir, dataset, backbone, "eval", 1)
    tr = FeatureStore(cache_dir, dataset, backbone, "train", n_views)
    kw = dict(model=clip_model, preprocess=preprocess, device=device,
              num_workers=num_workers, logger=logger)
    return TaskFeatures(
        task=task,
        train=tr.get(paths_of(task.train_base), **kw), train_y=labels_of(task.train_base),
        val=ev.get(paths_of(task.val_base), **kw), val_y=labels_of(task.val_base),
        test_base=ev.get(paths_of(task.test_base), **kw), test_base_y=labels_of(task.test_base),
        test_new=ev.get(paths_of(task.test_new), **kw), test_new_y=labels_of(task.test_new),
    )
