"""CLIP loading and cached image-feature extraction.

The image encoder is frozen in every method we compare, so image features are
computed once and cached on disk. Training then only runs the *text* encoder,
which is what makes the whole study feasible on a laptop (CPU / Apple MPS).

* eval features: CLIP's own preprocessing (resize + center crop), 1 view.
* train features: ``n_views`` random augmentations per image
  (RandomResizedCrop + horizontal flip). Each epoch, every training image uses
  one randomly chosen cached view -- an approximation of on-the-fly augmentation.
"""
from __future__ import annotations

import hashlib
import os
from typing import Dict, List, Sequence

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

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


def train_transform(size: int = 224, scale=(0.5, 1.0)):
    from torchvision import transforms as T

    return T.Compose([
        T.RandomResizedCrop(size, scale=scale, interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(CLIP_MEAN, CLIP_STD),
    ])


class _ImageViews(Dataset):
    def __init__(self, paths: Sequence[str], transform, n_views: int = 1):
        self.paths, self.transform, self.n_views = list(paths), transform, n_views

    def __len__(self):
        return len(self.paths) * self.n_views

    def __getitem__(self, i):
        with Image.open(self.paths[i // self.n_views]) as img:
            return self.transform(img.convert("RGB"))


class FeatureStore:
    """Per-image feature cache: ``{path: tensor[n_views, D]}`` stored in one file
    per (dataset, backbone, mode). Missing images are encoded on demand."""

    def __init__(self, cache_dir: str, dataset: str, backbone: str, mode: str, n_views: int = 1):
        assert mode in ("eval", "train")
        tag = hashlib.sha1(f"{backbone}|{mode}|{n_views}".encode()).hexdigest()[:8]
        os.makedirs(cache_dir, exist_ok=True)
        safe_bb = backbone.replace("/", "-").replace(os.sep, "-")[-40:]
        self.path = os.path.join(cache_dir, f"{dataset}_{safe_bb}_{mode}{n_views}_{tag}.pt")
        self.mode, self.n_views = mode, n_views
        self.data: Dict[str, torch.Tensor] = {}
        if os.path.isfile(self.path):
            self.data = torch.load(self.path, map_location="cpu")

    @torch.no_grad()
    def get(self, paths: Sequence[str], model, preprocess, device, batch_size: int = 64,
            num_workers: int = 2, logger=None) -> torch.Tensor:
        missing = sorted({p for p in paths if p not in self.data})
        if missing:
            if logger:
                logger.info(f"encoding {len(missing)} images x {self.n_views} view(s) "
                            f"[{self.mode}] -> {os.path.basename(self.path)}")
            tf = preprocess if self.mode == "eval" else train_transform()
            ds = _ImageViews(missing, tf, self.n_views)
            dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
            feats: List[torch.Tensor] = []
            for bi, x in enumerate(dl):
                f = model.encode_image(x.to(device)).float()
                feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
                if logger and (bi + 1) % 20 == 0:
                    logger.info(f"  encoded {min((bi + 1) * batch_size, len(ds))}/{len(ds)}")
            allf = torch.cat(feats).view(len(missing), self.n_views, -1)
            for p, f in zip(missing, allf):
                self.data[p] = f
            torch.save(self.data, self.path)
        out = torch.stack([self.data[p] for p in paths])  # [N, V, D]
        return out[:, 0] if self.n_views == 1 else out
