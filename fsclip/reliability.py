"""Base-class reliability estimation, adaptive weight normalization, and shuffling.

All computations run strictly under ``torch.no_grad()`` using only base-class
training image features, base-class training labels, and frozen handcrafted
base-class text anchors. Each original training image produces exactly one
decision by averaging cosine similarities across its cached augmented views
before taking ``argmax``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Tuple

import torch


@dataclass(frozen=True)
class ReliabilityEstimate:
    """Per-class original-image reliability and normalized consistency weights."""

    counts: torch.Tensor          # [C] int64: original training images per class
    hits: torch.Tensor            # [C] int64: correct original-image predictions per class
    reliability: torch.Tensor     # [C] float32: r_c = hits_c / counts_c
    raw_weights: torch.Tensor     # [C] float32: u_c = eps + r_c
    weights: torch.Tensor         # [C] float32: w_c = u_c / mean_j(u_j)
    image_preds: torch.Tensor     # [N] int64: per-original-image predicted class index
    eps: float
    all_weights_equal: bool


@dataclass(frozen=True)
class ShuffledWeights:
    """Independently permuted class weights for the mechanism control."""

    weights: torch.Tensor         # [C] float32: shuffled_weights[c] = adaptive_weights[perm[c]]
    permutation: List[int]        # length C bijection mapping destination class -> source class
    shuffle_seed: int             # 10000 + seed
    all_weights_equal: bool


def _validate_unit_compatible(tensor: torch.Tensor, name: str) -> torch.Tensor:
    """Convert to detached float32 CPU tensor and reject NaN/Inf or zero-norm vectors."""
    t = tensor.detach().to(device="cpu", dtype=torch.float32)
    if t.numel() == 0:
        raise ValueError(f"{name} must be nonempty")
    if not torch.isfinite(t).all():
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    norms = t.norm(dim=-1, keepdim=True)
    if (norms <= 0).any():
        raise ValueError(f"{name} contains zero-norm vector(s)")
    return t / norms


@torch.no_grad()
def compute_class_weights(
    reliability: torch.Tensor,
    eps: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """Compute raw weights ``u_c = eps + r_c`` and mean-1 normalized weights ``w_c``.

    Returns
    -------
    raw_weights, weights, all_weights_equal
    """
    if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and strictly positive, got {eps!r}")
    r = reliability.detach().to(device="cpu", dtype=torch.float32)
    if r.dim() != 1 or r.numel() == 0:
        raise ValueError("reliability must be a nonempty 1D tensor")
    if not torch.isfinite(r).all():
        raise ValueError("reliability contains non-finite values")
    if (r < 0.0).any() or (r > 1.0).any():
        raise ValueError("reliability values must lie in [0, 1]")

    raw = float(eps) + r
    mean_raw = raw.mean()
    weights = raw / mean_raw
    all_equal = bool((weights.max() - weights.min()).item() < 1e-12)
    return raw.detach(), weights.detach(), all_equal


@torch.no_grad()
def estimate_base_reliability(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    frozen_anchors: torch.Tensor,
    eps: float = 0.1,
) -> ReliabilityEstimate:
    """Estimate original-image reliability and mean-1 adaptive weights on base train data.

    Parameters
    ----------
    train_features:
        Base-class training features of shape ``[N, V, D]`` or ``[N, D]`` (treated as ``V=1``).
    train_labels:
        Integer class labels of shape ``[N]`` in ``[0, C)``. Every class ``0..C-1``
        must appear at least once.
    frozen_anchors:
        Frozen handcrafted base-class text features of shape ``[C, D]``.
    eps:
        Positive smoothing constant (default ``0.1``).
    """
    if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and strictly positive, got {eps!r}")

    if train_features.dim() == 2:
        x_in = train_features.unsqueeze(1)
    elif train_features.dim() == 3:
        x_in = train_features
    else:
        raise ValueError(f"train_features must be 2D [N,D] or 3D [N,V,D], got shape {tuple(train_features.shape)}")

    if frozen_anchors.dim() != 2:
        raise ValueError(f"frozen_anchors must be 2D [C,D], got shape {tuple(frozen_anchors.shape)}")
    if train_labels.dim() != 1:
        raise ValueError(f"train_labels must be 1D [N], got shape {tuple(train_labels.shape)}")

    n, v, d = x_in.shape
    c, d_a = frozen_anchors.shape
    if n < 1 or v < 1 or d < 1:
        raise ValueError(f"train_features dimensions must be positive, got {tuple(x_in.shape)}")
    if c < 1 or d_a != d:
        raise ValueError(f"frozen_anchors shape {tuple(frozen_anchors.shape)} incompatible with feature dim {d}")
    if train_labels.shape[0] != n:
        raise ValueError(f"train_labels length {train_labels.shape[0]} != number of images {n}")
    if train_labels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError(f"train_labels must have an integer dtype, got {train_labels.dtype}")

    y = train_labels.detach().to(device="cpu", dtype=torch.long)
    if (y < 0).any() or (y >= c).any():
        raise ValueError(f"train_labels out of bounds [0, {c - 1}]")

    counts = torch.bincount(y, minlength=c).to(dtype=torch.long)
    if (counts < 1).any():
        missing = [int(i) for i in torch.where(counts < 1)[0].tolist()]
        raise ValueError(f"Missing base class(es) in training data: {missing}")

    x_norm = _validate_unit_compatible(x_in, "train_features")     # [N, V, D]
    a_norm = _validate_unit_compatible(frozen_anchors, "frozen_anchors")  # [C, D]

    # Cosine similarity for each view against all C base anchors, then average over V views.
    sims = torch.einsum("nvd,cd->nvc", x_norm, a_norm)  # [N, V, C]
    mean_sims = sims.mean(dim=1)                        # [N, C]
    # PyTorch argmax on CPU deterministically breaks ties by picking the smallest class index.
    preds = mean_sims.argmax(dim=-1).to(dtype=torch.long)  # [N]

    correct_mask = (preds == y).to(dtype=torch.long)
    hits = torch.zeros(c, dtype=torch.long)
    hits.scatter_add_(0, y, correct_mask)

    reliability = hits.to(dtype=torch.float32) / counts.to(dtype=torch.float32)
    raw_weights, weights, all_equal = compute_class_weights(reliability, eps=eps)

    return ReliabilityEstimate(
        counts=counts.detach(),
        hits=hits.detach(),
        reliability=reliability.detach(),
        raw_weights=raw_weights.detach(),
        weights=weights.detach(),
        image_preds=preds.detach(),
        eps=float(eps),
        all_weights_equal=all_equal,
    )


@torch.no_grad()
def shuffle_class_weights(weights: torch.Tensor, seed: int) -> ShuffledWeights:
    """Permute class weights once using an isolated CPU Generator seeded with ``10000 + seed``.

    Does not touch global Python, NumPy, or PyTorch random streams.
    """
    w = weights.detach().to(device="cpu", dtype=torch.float32)
    if w.dim() != 1 or w.numel() == 0:
        raise ValueError("weights must be a nonempty 1D tensor")
    if not torch.isfinite(w).all():
        raise ValueError("weights contains non-finite values")

    shuffle_seed = 10000 + int(seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(shuffle_seed)
    perm_t = torch.randperm(w.numel(), generator=gen, dtype=torch.long)
    shuffled = w[perm_t].clone().detach()
    all_equal = bool((w.max() - w.min()).item() < 1e-12)
    return ShuffledWeights(
        weights=shuffled,
        permutation=[int(i) for i in perm_t.tolist()],
        shuffle_seed=shuffle_seed,
        all_weights_equal=all_equal,
    )
