"""CLIP loading and cached image-feature extraction.

The image encoder is frozen in every method we compare, so image features are
computed once and cached on disk. Training then only runs the *text* encoder,
which is what makes the whole study feasible on a laptop (CPU / Apple MPS).

* eval features: CLIP's own preprocessing (resize + center crop), 1 view.
* train features: ``n_views`` random augmentations per image
  (RandomResizedCrop + horizontal flip). In V2 mode (``strict_v2=True`` or
  ``aug_seed is not None``), each ``(image_id, view_idx)`` augmentation is
  seeded deterministically via SHA-256 without touching global RNG states, so
  loading order and cold/warm cache state never alter an image's views.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from typing import Any, Dict, List, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .data import stable_image_id
from .utils import atomic_torch_save

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def load_clip(backbone: str, device, download_root: str | None = None):
    """Load OpenAI CLIP in fp32 on ``device``.

    ``backbone`` may be a model name (e.g. ``ViT-B/16``) or a local ``.pt`` path
    (useful when the weight server is unreachable).
    """
    import clip

    model, preprocess = clip.load(backbone, device="cpu", jit=False, download_root=download_root)
    model = model.float().eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, preprocess


def train_transform(size: int = 224, scale: Tuple[float, float] = (0.5, 1.0)):
    from torchvision import transforms as T

    return T.Compose([
        T.RandomResizedCrop(size, scale=scale, interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(CLIP_MEAN, CLIP_STD),
    ])


def derive_view_seed(aug_seed: int, image_id: str, view_idx: int) -> int:
    """Derive a cross-process deterministic 63-bit integer seed via SHA-256."""
    payload = f"{int(aug_seed)}|{image_id}|{int(view_idx)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


class _ImageViews(Dataset):
    def __init__(
        self,
        paths: Sequence[str],
        transform,
        n_views: int = 1,
        image_ids: Sequence[str] | None = None,
        aug_seed: int | None = None,
    ):
        self.paths = list(paths)
        self.transform = transform
        self.n_views = n_views
        self.image_ids = list(image_ids) if image_ids is not None else None
        self.aug_seed = aug_seed

    def __len__(self) -> int:
        return len(self.paths) * self.n_views

    def __getitem__(self, i: int):
        img_idx = i // self.n_views
        view_idx = i % self.n_views
        with Image.open(self.paths[img_idx]) as img:
            rgb = img.convert("RGB")
            if self.aug_seed is None:
                return self.transform(rgb)
            img_id = self.image_ids[img_idx] if self.image_ids is not None else os.path.basename(self.paths[img_idx])
            seed = derive_view_seed(self.aug_seed, img_id, view_idx)
            py_state = random.getstate()
            try:
                random.seed(seed)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed)
                    return self.transform(rgb)
            finally:
                random.setstate(py_state)


class FeatureStore:
    """Per-image feature cache stored in one file per cache key.

    In legacy mode (``strict_v2=False`` and ``aug_seed is None``), preserves exact
    V1 cache layout ``{path: tensor[n_views, D]}``.
    In V2 mode (``strict_v2=True`` or ``aug_seed is not None``), isolates caches
    under a versioned SHA-256 key, verifies embedded metadata on load, writes
    atomically, and seeds augmentations deterministically per ``(image_id, view_idx)``.
    """

    def __init__(
        self,
        cache_dir: str,
        dataset: str,
        backbone: str,
        mode: str,
        n_views: int = 1,
        aug_seed: int | None = None,
        strict_v2: bool = False,
        backbone_id: str | None = None,
        data_root: str | None = None,
        aug_scale: Tuple[float, float] = (0.5, 1.0),
    ):
        if mode not in ("eval", "train") or n_views < 1:
            raise ValueError("Invalid feature mode or number of views")
        self.mode = mode
        self.n_views = n_views
        self.strict_v2 = bool(strict_v2 or aug_seed is not None)
        self.aug_seed = (0 if aug_seed is None else int(aug_seed)) if self.strict_v2 else None
        self.data_root = data_root
        self.aug_scale = (float(aug_scale[0]), float(aug_scale[1]))
        self.last_stats: Dict[str, Any] = {}

        os.makedirs(cache_dir, exist_ok=True)
        safe_bb = backbone.replace("/", "-").replace(os.sep, "-")[-40:]
        if self.strict_v2:
            self._meta = {
                "cache_version": "v2",
                "dataset": dataset,
                "backbone": backbone,
                "backbone_id": backbone_id or backbone,
                "mode": mode,
                "n_views": int(n_views),
                "aug_seed": int(self.aug_seed) if mode == "train" else None,
                "aug_scale": list(self.aug_scale) if mode == "train" else None,
            }
            meta_json = json.dumps(self._meta, sort_keys=True, separators=(",", ":"))
            tag = hashlib.sha256(meta_json.encode("utf-8")).hexdigest()[:12]
            self.path = os.path.join(cache_dir, f"v2_{dataset}_{safe_bb}_{mode}{n_views}_{tag}.pt")
        else:
            self._meta = None
            tag = hashlib.sha1(f"{backbone}|{mode}|{n_views}".encode()).hexdigest()[:8]
            self.path = os.path.join(cache_dir, f"{dataset}_{safe_bb}_{mode}{n_views}_{tag}.pt")

        self.data: Dict[str, torch.Tensor] = {}
        if os.path.isfile(self.path):
            loaded = torch.load(self.path, map_location="cpu", weights_only=True)
            if self.strict_v2:
                if not isinstance(loaded, dict) or "meta" not in loaded or "features" not in loaded:
                    raise ValueError(f"Unverified or malformed V2 cache file: {self.path}")
                if loaded["meta"] != self._meta:
                    raise ValueError(
                        f"Cache metadata mismatch for {self.path}: "
                        f"expected {self._meta}, got {loaded['meta']}"
                    )
                self.data = dict(loaded["features"])
            else:
                self.data = dict(loaded)

    def _key_for(self, path: str) -> str:
        if self.strict_v2:
            return stable_image_id(path, self.data_root)
        return path

    @torch.no_grad()
    def get(
        self,
        paths: Sequence[str],
        model,
        preprocess,
        device,
        batch_size: int = 64,
        num_workers: int = 2,
        logger=None,
    ) -> torch.Tensor:
        keys = [self._key_for(p) for p in paths]
        if self.strict_v2 and len(set(keys)) != len(set(os.path.realpath(p) for p in paths)):
            raise ValueError("Non-unique stable image identifiers detected in FeatureStore.get")

        missing_pairs: Dict[str, str] = {}
        for p, k in zip(paths, keys):
            if k not in self.data and k not in missing_pairs:
                missing_pairs[k] = p
        missing_keys = sorted(missing_pairs.keys())
        missing_paths = [missing_pairs[k] for k in missing_keys]

        n_unique = len(set(keys))
        n_encoded = len(missing_keys)
        n_hits = n_unique - n_encoded
        t0 = time.perf_counter()

        if missing_paths:
            if logger:
                logger.info(f"encoding {len(missing_paths)} images x {self.n_views} view(s) "
                            f"[{self.mode}] -> {os.path.basename(self.path)}")
            tf = preprocess if self.mode == "eval" else train_transform(
                model.visual.input_resolution, scale=self.aug_scale
            )
            ds = _ImageViews(
                missing_paths,
                tf,
                self.n_views,
                image_ids=missing_keys if self.strict_v2 else None,
                aug_seed=self.aug_seed if (self.strict_v2 and self.mode == "train") else None,
            )
            dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
            feats: List[torch.Tensor] = []
            if self.strict_v2:
                with torch.random.fork_rng(devices=[]):
                    for bi, x in enumerate(dl):
                        f = model.encode_image(x.to(device)).float()
                        feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
                        if logger and (bi + 1) % 20 == 0:
                            logger.info(f"  encoded {min((bi + 1) * batch_size, len(ds))}/{len(ds)}")
            else:
                for bi, x in enumerate(dl):
                    f = model.encode_image(x.to(device)).float()
                    feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
                    if logger and (bi + 1) % 20 == 0:
                        logger.info(f"  encoded {min((bi + 1) * batch_size, len(ds))}/{len(ds)}")
            allf = torch.cat(feats).view(len(missing_paths), self.n_views, -1)
            for k, f in zip(missing_keys, allf):
                self.data[k] = f
            if self.strict_v2:
                atomic_torch_save({"meta": self._meta, "features": self.data}, self.path)
            else:
                atomic_torch_save(self.data, self.path)

        encode_time_s = time.perf_counter() - t0
        self.last_stats = {
            "mode": self.mode,
            "n_requested": len(paths),
            "n_unique": n_unique,
            "n_hits": n_hits,
            "n_encoded": n_encoded,
            "encode_time_s": encode_time_s,
            "cache_path": self.path,
            "cache_hit_all": (n_encoded == 0),
        }
        out = torch.stack([self.data[k] for k in keys])  # [N, V, D]
        return out[:, 0] if self.n_views == 1 else out
