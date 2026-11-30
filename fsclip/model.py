"""Text-prompt learning on a frozen CLIP (CoOp-style) + consistency constraint.

Only ``PromptLearner.ctx`` (n_ctx x 512 = 2,048 parameters for ViT-B/16) is
trainable. The same learned context is shared by all classes, so it can be
applied to *new* classes at test time by simply re-building their prompts.

Objective (ours):
    L = CE(logits_base, y) + lambda * mean_c [ 1 - cos(t_c, t_c^clip) ]
where t_c is the text feature produced with the learned context and t_c^clip
is the frozen feature of the hand-crafted prompt (e.g. "a photo of a {}, a type
of flower."). lambda = 0 recovers CoOp. This is the same family of constraint
as KgCoOp (Yao et al., CVPR 2023), which uses squared L2 distance between the
normalised features (= 2 - 2cos, i.e. equivalent up to a factor 2).
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextEncoder(nn.Module):
    """CLIP text transformer that accepts token *embeddings* instead of ids."""

    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection

    def forward(self, prompts: torch.Tensor, eot_idx: torch.Tensor) -> torch.Tensor:
        x = prompts + self.positional_embedding
        x = x.permute(1, 0, 2)  # NLD -> LND (OpenAI CLIP convention)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x)
        # features at the EOT token (index precomputed on CPU; see PromptLearner)
        x = x[torch.arange(x.shape[0], device=x.device), eot_idx]
        return x @ self.text_projection


class PromptLearner(nn.Module):
    def __init__(self, clip_model, n_ctx: int = 4, ctx_init: str | None = "a photo of a",
                 device=None):
        super().__init__()
        import clip

        self._clip_tokenize = clip.tokenize
        self.token_embedding = clip_model.token_embedding
        self.n_ctx = n_ctx
        self.device = device or next(clip_model.parameters()).device
        dim = clip_model.ln_final.weight.shape[0]
        if ctx_init:
            ctx_init = ctx_init.replace("_", " ")
            assert len(ctx_init.split()) == n_ctx, "ctx_init must have n_ctx words"
            tok = clip.tokenize(ctx_init).long().to(self.device)
            with torch.no_grad():
                emb = self.token_embedding(tok)
            ctx = emb[0, 1:1 + n_ctx].clone()
            self.prefix_text = ctx_init
        else:
            ctx = torch.empty(n_ctx, dim, device=self.device).normal_(std=0.02)
            self.prefix_text = " ".join(["X"] * n_ctx)
        self.ctx = nn.Parameter(ctx.float())
        self._cache: Dict[tuple, tuple] = {}

    def _buffers_for(self, classnames: Sequence[str]):
        key = tuple(classnames)
        if key not in self._cache:
            prompts = [f"{self.prefix_text} {c.replace('_', ' ')}." for c in classnames]
            tok = self._clip_tokenize(prompts)
            # EOT token has the largest id; computing argmax on CPU avoids
            # int-argmax gaps on some MPS builds.
            eot = tok.long().argmax(dim=-1).to(self.device)
            with torch.no_grad():
                emb = self.token_embedding(tok.long().to(self.device)).float()
            self._cache[key] = (emb[:, :1], emb[:, 1 + self.n_ctx:], eot)
        return self._cache[key]

    def forward(self, classnames: Sequence[str]):
        prefix, suffix, eot = self._buffers_for(classnames)
        ctx = self.ctx.unsqueeze(0).expand(len(classnames), -1, -1)
        return torch.cat([prefix, ctx, suffix], dim=1), eot


class PromptCLIP(nn.Module):
    """Frozen CLIP + learnable text context. Works on cached image features."""

    def __init__(self, clip_model, template: str, n_ctx: int = 4,
                 ctx_init: str | None = "a photo of a"):
        super().__init__()
        self.clip_model = clip_model
        self.template = template
        self.text_encoder = TextEncoder(clip_model)
        self.prompt_learner = PromptLearner(clip_model, n_ctx, ctx_init)
        self.logit_scale = clip_model.logit_scale.exp().item()  # 100.0 for CLIP
        self._frozen: Dict[tuple, torch.Tensor] = {}

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [self.prompt_learner.ctx]

    @torch.no_grad()
    def frozen_text_features(self, classnames: Sequence[str]) -> torch.Tensor:
        """Normalised features of the hand-crafted prompts (zero-shot classifier)."""
        import clip

        key = tuple(classnames)
        if key not in self._frozen:
            dev = self.prompt_learner.ctx.device
            tok = clip.tokenize([self.template.format(c.replace("_", " ")) for c in classnames])
            eot = tok.long().argmax(dim=-1).to(dev)
            # identical to clip_model.encode_text(tok), but EOT index computed on CPU
            emb = self.clip_model.token_embedding(tok.long().to(dev)).float()
            f = self.text_encoder(emb, eot).float()
            self._frozen[key] = f / f.norm(dim=-1, keepdim=True)
        return self._frozen[key]

    def learned_text_features(self, classnames: Sequence[str]) -> torch.Tensor:
        prompts, eot = self.prompt_learner(classnames)
        f = self.text_encoder(prompts, eot).float()
        return f / f.norm(dim=-1, keepdim=True)

    def logits(self, img_feats: torch.Tensor, text_feats: torch.Tensor) -> torch.Tensor:
        return self.logit_scale * img_feats @ text_feats.t()


def consistency_loss(learned: torch.Tensor, frozen: torch.Tensor) -> torch.Tensor:
    """Mean (1 - cosine) between learned and frozen class text features (both normalised)."""
    return (1.0 - (learned * frozen).sum(dim=-1)).mean()


def total_loss(logits, labels, learned, frozen, lam: float):
    ce = F.cross_entropy(logits, labels)
    cons = consistency_loss(learned, frozen)
    return ce + lam * cons, ce.detach(), cons.detach()
