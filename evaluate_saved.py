"""Re-score the official test split with archived contexts, keeping paired predictions."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from fsclip.data import TEMPLATES, build_task, load_index
from fsclip.features import FeatureStore, load_clip
from fsclip.model import PromptCLIP
from fsclip.utils import pick_device
from verify_results import ARCHIVE


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache", default="cache/replay")
    parser.add_argument("--out", type=Path, default=Path("outputs/paired.csv"))
    args = parser.parse_args()
    task = build_task(load_index("flowers102", "data"), 4, 1)
    if task.split_source != "oxford_official":
        raise ValueError("Use the official Flowers102 split")
    device = pick_device(args.device)
    backbone, transform = load_clip("ViT-B/16", device)
    store = FeatureStore(args.cache, "flowers102", "ViT-B/16", "eval")
    model = PromptCLIP(backbone, TEMPLATES["flowers102"])
    contexts = []
    for lam in (0, 8):
        ck = torch.load(ARCHIVE / f"prompt_lam{lam}.pt", map_location="cpu", weights_only=True)
        if (ck["base_classnames"] != task.base_classnames or ck["new_classnames"] != task.new_classnames
                or ck["lam"] != lam or ck["seed"] != 1 or ck["shots"] != 4):
            raise ValueError("Checkpoint and evaluation protocol differ")
        contexts.append(ck["ctx"])
    rows = []
    for group, items, names in (("base", task.test_base, task.base_classnames),
                                ("new", task.test_new, task.new_classnames)):
        paths, labels = zip(*items)
        features = store.get(paths, backbone, transform, device, num_workers=0).to(device)
        classifiers = [model.frozen_text_features(names)]
        for ctx in contexts:
            model.prompt_learner.ctx.copy_(ctx)
            classifiers.append(model.learned_text_features(names))
        predictions = [model.logits(features, t).argmax(-1).cpu().tolist() for t in classifiers]
        print(group, len(items), [sum(a == b for a, b in zip(labels, pred)) for pred in predictions])
        for path, y, z, c, o in zip(paths, labels, *predictions):
            rows.append([group, Path(path).name, names[y], names[z], names[c], names[o]])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "image", "truth", "zero", "coop", "lambda8"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
