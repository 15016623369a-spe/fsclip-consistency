"""Classify arbitrary images with a learned prompt (for live demos).

  python predict.py --ckpt outputs/demo/<stamp>/prompt_lam8.pt --images my_flower.jpg other.jpg
  python predict.py --ckpt outputs/v2/flowers102_k4/checkpoints/adaptive_seed1.pt --images a.jpg --classes new

--classes: base | new | all (default all). Shows zero-shot CLIP next to the learned prompt.
Works with both V1 and V2 prompt checkpoints without requiring training data or class weights.
"""
from __future__ import annotations

import argparse

import torch
from PIL import Image

from fsclip.engine import predict_topk
from fsclip.features import load_clip
from fsclip.model import PromptCLIP
from fsclip.utils import pick_device


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--classes", default="all", choices=["base", "new", "all"])
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backbone", default=None, help="optional override for CLIP backbone name or local .pt path")
    a = ap.parse_args(argv)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    device = pick_device(a.device)
    backbone = a.backbone or ck["backbone"]
    clip_model, preprocess = load_clip(backbone, device)
    names = {"base": ck["base_classnames"], "new": ck["new_classnames"],
             "all": ck["base_classnames"] + ck["new_classnames"]}[a.classes]
    m = PromptCLIP(clip_model, ck["template"], ck["n_ctx"], ck["ctx_init"])
    with torch.no_grad():
        m.prompt_learner.ctx.copy_(ck["ctx"].to(device))
        learned, frozen = m.learned_text_features(names), m.frozen_text_features(names)
        x = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in a.images]).to(device)
        f = clip_model.encode_image(x).float()
        f = f / f.norm(dim=-1, keepdim=True)
    lp, li = predict_topk(m, f, learned, a.topk)
    zp, zi = predict_topk(m, f, frozen, a.topk)
    method_tag = f", method={ck['method']}" if "method" in ck else ""
    weight_tag = f", weights={ck['weight_source']}" if "weight_source" in ck else ""
    print(f"prompt: {a.ckpt} (dataset={ck['dataset']}, K={ck['shots']}, λ={ck['lam']:g}{method_tag}{weight_tag}) | "
          f"label space: {a.classes} ({len(names)} classes; base={len(ck['base_classnames'])})")
    for j, p in enumerate(a.images):
        print(f"\n{p}")
        print(f"  {'rank':<5}{'learned prompt':<34}{'zero-shot CLIP':<34}")
        for q in range(li.shape[1]):
            ln, zn = names[li[j, q]], names[zi[j, q]]
            tag = lambda n: "" if a.classes != "all" else (" [new]" if n in ck["new_classnames"] else " [base]")
            print(f"  {q + 1:<5}{(ln + tag(ln))[:26]:<26}{float(lp[j, q]):>6.1%}  "
                  f"{(zn + tag(zn))[:26]:<26}{float(zp[j, q]):>6.1%}")


if __name__ == "__main__":
    main()
