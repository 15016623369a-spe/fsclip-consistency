"""Training / evaluation routines shared by run_experiment.py and demo.py."""
from __future__ import annotations

import math
import time
from typing import Dict, List, Sequence

import numpy as np
import torch

from .model import PromptCLIP, consistency_loss, total_loss
from .utils import device_memory_mb, peak_rss_mb, reset_peak_memory

DEFAULT_EPOCHS = {1: 50, 2: 100, 4: 100, 8: 100, 16: 100}


@torch.no_grad()
def predict_logits(
    model: PromptCLIP,
    img_feats: torch.Tensor,
    text_feats: torch.Tensor,
    bs: int = 2048,
) -> torch.Tensor:
    """Compute pre-softmax logits ``[N, C]`` on CPU without modifying RNG state."""
    if not len(img_feats) or bs < 1:
        raise ValueError("Expected nonempty image features and positive batch size")
    dev = text_feats.device
    chunks = []
    for i in range(0, len(img_feats), bs):
        chunks.append(model.logits(img_feats[i:i + bs].to(dev), text_feats).cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def accuracy(model: PromptCLIP, img_feats: torch.Tensor, labels: torch.Tensor,
             text_feats: torch.Tensor, bs: int = 2048) -> float:
    if not len(labels) or len(img_feats) != len(labels) or bs < 1:
        raise ValueError("Expected nonempty aligned inputs and a positive batch size")
    dev = text_feats.device
    correct = 0
    for i in range(0, len(img_feats), bs):
        logits = model.logits(img_feats[i:i + bs].to(dev), text_feats)
        correct += (logits.argmax(-1).cpu() == labels[i:i + bs]).sum().item()
    return 100.0 * correct / max(1, len(img_feats))


@torch.no_grad()
def predict_topk(model: PromptCLIP, img_feats: torch.Tensor, text_feats: torch.Tensor, k: int = 3):
    logits = model.logits(img_feats.to(text_feats.device), text_feats)
    p = logits.softmax(-1)
    v, i = p.topk(min(k, p.shape[-1]), dim=-1)
    return v.cpu(), i.cpu()


def lr_at(epoch: int, epochs: int, base_lr: float, warmup_lr: float = 1e-5) -> float:
    """CoOp schedule: 1 constant warm-up epoch, then cosine decay."""
    if epoch == 0:
        return warmup_lr
    return 0.5 * base_lr * (1 + math.cos(math.pi * epoch / epochs))


def train_prompt(model: PromptCLIP, train_feats: torch.Tensor, train_labels: torch.Tensor,
                 classnames: Sequence[str], lam: float, epochs: int, device,
                 lr: float = 2e-3, batch_size: int = 32, momentum: float = 0.9,
                 weight_decay: float = 5e-4, logger=None, log_every: int = 10,
                 val=None, class_weights: torch.Tensor | None = None) -> Dict:
    """Train the shared text context on cached base-class features.

    train_feats: [N, V, D] (V cached augmented views) or [N, D].
    val: optional (val_feats, val_labels) evaluated at log points (for logging only;
         the *last-epoch* model is always the one returned, as in CoOp).
    class_weights: optional length-C non-negative tensor weighting per-class text
         consistency loss only (never applied to image logits or cross-entropy).
    """
    if epochs < 1 or batch_size < 1 or not math.isfinite(lam) or lam < 0:
        raise ValueError("Expected positive epochs and batch size, finite lambda >= 0")
    if not len(train_feats) or len(train_feats) != len(train_labels):
        raise ValueError("Expected nonempty and aligned training features and labels")
    if train_feats.dim() == 2:
        train_feats = train_feats.unsqueeze(1)
    n, v, _ = train_feats.shape
    params = model.trainable_parameters()
    opt = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    frozen = model.frozen_text_features(classnames)
    weights_dev: torch.Tensor | None = None
    if class_weights is not None:
        # Validate upfront before the first optimization step.
        _ = consistency_loss(frozen, frozen, class_weights=class_weights)
        weights_dev = class_weights.detach().to(device=device, dtype=torch.float32)
    hist: List[Dict] = []
    reset_peak_memory(device)
    t0 = time.perf_counter()
    steps = 0
    for ep in range(epochs):
        for g in opt.param_groups:
            g["lr"] = lr_at(ep, epochs, lr)
        perm = torch.randperm(n)
        views = torch.randint(0, v, (n,))
        tot = {"loss": 0.0, "ce": 0.0, "cons": 0.0, "weighted_cons": 0.0, "unweighted_cons": 0.0, "acc": 0.0}
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            x = train_feats[idx, views[idx]].to(device)
            y = train_labels[idx].to(device)
            txt = model.learned_text_features(classnames)
            logits = model.logits(x, txt)
            loss, ce, cons = total_loss(logits, y, txt, frozen, lam, class_weights=weights_dev)
            with torch.no_grad():
                unweighted_cons = consistency_loss(txt.detach(), frozen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
            b = len(idx)
            tot["loss"] += loss.item() * b
            tot["ce"] += ce.item() * b
            tot["cons"] += cons.item() * b
            tot["weighted_cons"] += cons.item() * b
            tot["unweighted_cons"] += unweighted_cons.item() * b
            tot["acc"] += (logits.argmax(-1) == y).float().sum().item()
        rec = {k: v_ / n for k, v_ in tot.items()}
        rec["acc"] *= 100
        rec.update(epoch=ep + 1, lr=opt.param_groups[0]["lr"])
        last = ep + 1 == epochs
        if (ep + 1) % log_every == 0 or ep == 0 or last:
            if val is not None:
                with torch.no_grad():
                    rec["val_acc"] = accuracy(model, val[0], val[1],
                                              model.learned_text_features(classnames))
            if logger:
                msg = (f"  ep {ep + 1:3d}/{epochs} lr {rec['lr']:.2e} loss {rec['loss']:.4f} "
                       f"(ce {rec['ce']:.4f}, w_cons {rec['weighted_cons']:.4f}, "
                       f"1-cos {rec['unweighted_cons']:.4f}) train_acc {rec['acc']:.1f}")
                if "val_acc" in rec:
                    msg += f" val_acc {rec['val_acc']:.1f}"
                logger.info(msg)
        hist.append(rec)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    return {
        "history": hist,
        "train_time_s": time.perf_counter() - t0,
        "steps": steps,
        "device_mem_mb": device_memory_mb(device),
        "peak_rss_mb": peak_rss_mb(),
    }


def linear_probe(train_feats: torch.Tensor, train_labels: torch.Tensor,
                 val_feats: torch.Tensor, val_labels: torch.Tensor,
                 test_feats: torch.Tensor, test_labels: torch.Tensor,
                 cs=(0.01, 0.1, 1.0, 10.0, 100.0), seed: int = 0) -> Dict:
    """Logistic regression on frozen features (base classes only).
    C is chosen on the base-class validation set."""
    from sklearn.linear_model import LogisticRegression

    if train_feats.dim() == 3:  # use every cached view as a sample
        v = train_feats.shape[1]
        train_labels = train_labels.repeat_interleave(v)
        train_feats = train_feats.reshape(-1, train_feats.shape[-1])
    Xtr, ytr = train_feats.numpy(), train_labels.numpy()
    t0 = time.perf_counter()
    best = (-1.0, None, None)
    for c in cs:
        clf = LogisticRegression(C=c, max_iter=2000, random_state=seed)
        clf.fit(Xtr, ytr)
        acc = 100.0 * float((clf.predict(val_feats.numpy()) == val_labels.numpy()).mean())
        if acc > best[0]:
            best = (acc, c, clf)
    test_acc = 100.0 * float((best[2].predict(test_feats.numpy()) == test_labels.numpy()).mean())
    return {"val_acc": best[0], "C": best[1], "base_acc": test_acc,
            "train_time_s": time.perf_counter() - t0}


def labels_of(items) -> torch.Tensor:
    return torch.tensor([y for _, y in items], dtype=torch.long)


def paths_of(items) -> List[str]:
    return [p for p, _ in items]


def summarize(values: Sequence[float]) -> str:
    a = np.asarray(values, dtype=float)
    return f"{a.mean():.2f} ± {a.std(ddof=0):.2f}" if len(a) > 1 else f"{a.mean():.2f}"
