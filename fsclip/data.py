"""Dataset indexing, base-to-new split and few-shot sampling.

This module is deliberately torch-free so that the split logic can be unit
tested without a GPU environment. Images are only referenced by path here;
loading/encoding happens in ``features.py``.

Supported datasets
------------------
* ``flowers102``  -- Oxford Flowers102 (Nilsback & Zisserman, 2008)
* ``pets``        -- Oxford-IIIT Pet (Parkhi et al., 2012)

Split policy
------------
1. If the CoOp benchmark split file (``split_zhou_OxfordFlowers.json`` /
   ``split_zhou_OxfordPets.json``) is present in the dataset folder, it is used
   (train/val/test identical to CoOp / CoCoOp / KgCoOp / CoPrompt).
2. Otherwise we fall back to the *official* Oxford split shipped with the raw
   data (Flowers: setid.mat; Pets: trainval.txt/test.txt with a fixed,
   seed-0, per-class 80/20 train/val split of trainval). The split actually
   used is recorded in every log / result file (``split_source``).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

Item = Tuple[str, int]  # (absolute image path, label in [0, num_classes))

# Order follows imagelabels.mat labels 1..102 (same as CoOp's cat_to_name.json).
FLOWERS102_CLASSNAMES = [
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea",
    "english marigold", "tiger lily", "moon orchid", "bird of paradise", "monkshood",
    "globe thistle", "snapdragon", "colt's foot", "king protea", "spear thistle",
    "yellow iris", "globe-flower", "purple coneflower", "peruvian lily",
    "balloon flower", "giant white arum lily", "fire lily", "pincushion flower",
    "fritillary", "red ginger", "grape hyacinth", "corn poppy",
    "prince of wales feathers", "stemless gentian", "artichoke", "sweet william",
    "carnation", "garden phlox", "love in the mist", "mexican aster",
    "alpine sea holly", "ruby-lipped cattleya", "cape flower", "great masterwort",
    "siam tulip", "lenten rose", "barbeton daisy", "daffodil", "sword lily",
    "poinsettia", "bolero deep blue", "wallflower", "marigold", "buttercup",
    "oxeye daisy", "common dandelion", "petunia", "wild pansy", "primula",
    "sunflower", "pelargonium", "bishop of llandaff", "gaura", "geranium",
    "orange dahlia", "pink-yellow dahlia", "cautleya spicata", "japanese anemone",
    "black-eyed susan", "silverbush", "californian poppy", "osteospermum",
    "spring crocus", "bearded iris", "windflower", "tree poppy", "gazania",
    "azalea", "water lily", "rose", "thorn apple", "morning glory",
    "passion flower", "lotus", "toad lily", "anthurium", "frangipani", "clematis",
    "hibiscus", "columbine", "desert-rose", "tree mallow", "magnolia", "cyclamen",
    "watercress", "canna lily", "hippeastrum", "bee balm", "ball moss", "foxglove",
    "bougainvillea", "camellia", "mallow", "mexican petunia", "bromelia",
    "blanket flower", "trumpet creeper", "blackberry lily",
]
assert len(FLOWERS102_CLASSNAMES) == 102

# Hand-crafted templates (as in CoOp / KgCoOp) used for zero-shot CLIP and as
# the *frozen* text anchors of the consistency loss.
TEMPLATES = {
    "flowers102": "a photo of a {}, a type of flower.",
    "pets": "a photo of a {}, a type of pet.",
}

DATASET_DIRS = {"flowers102": "flowers-102", "pets": "oxford-iiit-pet"}
ZHOU_SPLIT_FILES = {
    "flowers102": "split_zhou_OxfordFlowers.json",
    "pets": "split_zhou_OxfordPets.json",
}


@dataclass
class DatasetIndex:
    name: str
    classnames: List[str]
    train: List[Item]
    val: List[Item]
    test: List[Item]
    split_source: str

    def summary(self) -> str:
        return (f"{self.name}: {len(self.classnames)} classes | train {len(self.train)} "
                f"| val {len(self.val)} | test {len(self.test)} | split={self.split_source}")


@dataclass
class Base2NewTask:
    """A few-shot base-to-new task. Labels inside each list are *local*:
    base lists use [0, n_base), new lists use [0, n_new)."""
    dataset: str
    shots: int
    seed: int
    base_classnames: List[str]
    new_classnames: List[str]
    train_base: List[Item]
    val_base: List[Item]
    test_base: List[Item]
    test_new: List[Item]
    split_source: str
    meta: Dict = field(default_factory=dict)

    def summary(self) -> str:
        return (f"[{self.dataset}] K={self.shots} seed={self.seed} | base classes "
                f"{len(self.base_classnames)} / new classes {len(self.new_classnames)} | "
                f"train(base) {len(self.train_base)} | val(base) {len(self.val_base)} | "
                f"test base {len(self.test_base)} / new {len(self.test_new)} | split={self.split_source}")


# --------------------------------------------------------------------------
# Raw indexing
# --------------------------------------------------------------------------

def _read_zhou_split(path: str, image_dir: str) -> Tuple[Dict[str, List[Item]], List[str]]:
    with open(path) as f:
        js = json.load(f)
    names: Dict[int, str] = {}
    out = {}
    for split in ("train", "val", "test"):
        items = []
        for impath, label, cname in js[split]:
            label = int(label)
            items.append((os.path.join(image_dir, impath), label))
            names[label] = cname
        out[split] = items
    n = max(names) + 1
    classnames = [names[i] for i in range(n)]
    return out, classnames


def stable_image_id(path: str, root: str | None = None) -> str:
    """Return a deterministic, OS-independent image identifier (never using Python hash())."""
    if root is not None:
        try:
            rel = os.path.relpath(os.path.realpath(path), os.path.realpath(root))
            if not rel.startswith(".."):
                return rel.replace(os.sep, "/")
        except ValueError:
            pass
    return os.path.basename(path)


def index_fingerprint(index: DatasetIndex, root: str | None = None) -> str:
    """Compute a deterministic SHA-256 fingerprint of class order and split image IDs."""
    payload = {
        "name": index.name,
        "split_source": index.split_source,
        "classnames": list(index.classnames),
        "train": [[stable_image_id(p, root), int(y)] for p, y in index.train],
        "val": [[stable_image_id(p, root), int(y)] for p, y in index.val],
        "test": [[stable_image_id(p, root), int(y)] for p, y in index.test],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def index_flowers102(root: str, split: str = "auto") -> DatasetIndex:
    if split not in ("auto", "official", "zhou"):
        raise ValueError(f"Unknown split policy {split!r}; choose from ('auto', 'official', 'zhou')")
    d = os.path.join(root, DATASET_DIRS["flowers102"])
    img_dir = os.path.join(d, "jpg")
    zhou = os.path.join(d, ZHOU_SPLIT_FILES["flowers102"])
    if split == "zhou":
        if not os.path.isfile(zhou):
            raise FileNotFoundError(f"Requested Zhou split not found: {zhou}")
        splits, names = _read_zhou_split(zhou, img_dir)
        return DatasetIndex("flowers102", names, splits["train"], splits["val"],
                            splits["test"], "coop_zhou")
    if split == "auto" and os.path.isfile(zhou):
        splits, names = _read_zhou_split(zhou, img_dir)
        return DatasetIndex("flowers102", names, splits["train"], splits["val"],
                            splits["test"], "coop_zhou")
    from scipy.io import loadmat  # local import: only needed for the official MAT files

    labels_path = os.path.join(d, "imagelabels.mat")
    setid_path = os.path.join(d, "setid.mat")
    if not os.path.isfile(labels_path) or not os.path.isfile(setid_path):
        raise FileNotFoundError(f"Official Flowers102 split files missing in {d}")

    labels = loadmat(labels_path)["labels"][0]  # 1..102
    setid = loadmat(setid_path)

    def make(key: str) -> List[Item]:
        ids = sorted(int(i) for i in setid[key][0])
        return [(os.path.join(img_dir, f"image_{i:05d}.jpg"), int(labels[i - 1]) - 1) for i in ids]

    return DatasetIndex("flowers102", list(FLOWERS102_CLASSNAMES), make("trnid"),
                        make("valid"), make("tstid"), "oxford_official")


def _pets_classname(stem: str) -> str:
    return " ".join(stem.split("_")[:-1]).lower()


def index_pets(root: str, val_ratio: float = 0.2, split: str = "auto") -> DatasetIndex:
    if split not in ("auto", "official", "zhou"):
        raise ValueError(f"Unknown split policy {split!r}; choose from ('auto', 'official', 'zhou')")
    d = os.path.join(root, DATASET_DIRS["pets"])
    img_dir = os.path.join(d, "images")
    zhou = os.path.join(d, ZHOU_SPLIT_FILES["pets"])
    if split == "zhou":
        if not os.path.isfile(zhou):
            raise FileNotFoundError(f"Requested Zhou split not found: {zhou}")
        splits, names = _read_zhou_split(zhou, img_dir)
        return DatasetIndex("pets", names, splits["train"], splits["val"], splits["test"],
                            "coop_zhou")
    if split == "auto" and os.path.isfile(zhou):
        splits, names = _read_zhou_split(zhou, img_dir)
        return DatasetIndex("pets", names, splits["train"], splits["val"], splits["test"],
                            "coop_zhou")

    def read(fname: str) -> List[Tuple[str, int, str]]:
        fpath = os.path.join(d, "annotations", fname)
        if not os.path.isfile(fpath):
            raise FileNotFoundError(f"Official Pets annotation file missing: {fpath}")
        rows = []
        with open(fpath) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                stem, cls_id = line.split()[:2]
                rows.append((stem, int(cls_id) - 1, _pets_classname(stem)))
        return rows

    trainval, test = read("trainval.txt"), read("test.txt")
    names: Dict[int, str] = {}
    for _, y, n in trainval + test:
        names[y] = n
    classnames = [names[i] for i in range(max(names) + 1)]

    # Deterministic per-class train/val split of trainval (seed fixed to 0,
    # independent of the experiment seed, so the split never changes).
    by_cls: Dict[int, List[str]] = defaultdict(list)
    for stem, y, _ in trainval:
        by_cls[y].append(stem)
    rng = random.Random(0)
    train, val = [], []
    for y in sorted(by_cls):
        stems = sorted(by_cls[y])
        rng.shuffle(stems)
        n_val = max(1, round(len(stems) * val_ratio))
        val += [(os.path.join(img_dir, s + ".jpg"), y) for s in stems[:n_val]]
        train += [(os.path.join(img_dir, s + ".jpg"), y) for s in stems[n_val:]]
    test_items = [(os.path.join(img_dir, s + ".jpg"), y) for s, y, _ in test]
    return DatasetIndex("pets", classnames, train, val, test_items, "oxford_official+val20")


def ensure_downloaded(name: str, root: str) -> None:
    """Download via torchvision (files come from the official Oxford VGG pages)."""
    d = os.path.join(root, DATASET_DIRS[name])
    marker = {"flowers102": os.path.join(d, "imagelabels.mat"),
              "pets": os.path.join(d, "annotations", "test.txt")}[name]
    jpg_dir = os.path.join(d, "jpg" if name == "flowers102" else "images")
    if os.path.isfile(marker) and os.path.isdir(jpg_dir):
        return
    import torchvision  # noqa: F401  (heavy import only when needed)
    from torchvision import datasets

    os.makedirs(root, exist_ok=True)
    if name == "flowers102":
        datasets.Flowers102(root, split="test", download=True)
    else:
        datasets.OxfordIIITPet(root, split="test", download=True)


def load_index(name: str, root: str, download: bool = True, split: str = "auto") -> DatasetIndex:
    if name not in DATASET_DIRS:
        raise ValueError(f"unknown dataset {name!r}; choose from {list(DATASET_DIRS)}")
    if download:
        ensure_downloaded(name, root)
    return index_flowers102(root, split=split) if name == "flowers102" else index_pets(root, split=split)


# --------------------------------------------------------------------------
# Base-to-new + few-shot
# --------------------------------------------------------------------------

def base_new_classes(num_classes: int) -> Tuple[List[int], List[int]]:
    """CoCoOp protocol: first ceil(N/2) labels are base, the rest are new."""
    m = math.ceil(num_classes / 2)
    return list(range(m)), list(range(m, num_classes))


def _subset(items: Sequence[Item], classes: Sequence[int]) -> List[Item]:
    remap = {c: i for i, c in enumerate(classes)}
    return [(p, remap[y]) for p, y in items if y in remap]


def sample_few_shot(
    items: Sequence[Item],
    shots: int,
    seed: int,
    num_classes: int | None = None,
    strict: bool = False,
    classnames: Sequence[str] | None = None,
) -> List[Item]:
    """Sample ``shots`` images per class.

    When ``strict=True``, raises ``ValueError`` if any class is missing or has
    fewer than ``shots`` available images.
    """
    by_cls: Dict[int, List[Item]] = defaultdict(list)
    for it in items:
        by_cls[it[1]].append(it)
    rng = random.Random(seed)
    out: List[Item] = []
    class_ids = list(range(num_classes)) if num_classes is not None else sorted(by_cls)
    for y in class_ids:
        pool = sorted(by_cls.get(y, []))
        if strict and len(pool) < shots:
            cname = classnames[y] if classnames is not None and y < len(classnames) else str(y)
            raise ValueError(
                f"Class {y} ({cname!r}) has only {len(pool)} images, fewer than requested K={shots}"
            )
        if not pool:
            continue
        out += pool if len(pool) <= shots else rng.sample(pool, shots)
    return out


def build_task(
    index: DatasetIndex,
    shots: int,
    seed: int,
    strict_shots: bool = False,
) -> Base2NewTask:
    if shots < 1:
        raise ValueError("shots must be positive")
    if not index.classnames or len(set(index.classnames)) != len(index.classnames):
        raise ValueError("Dataset classnames must be nonempty and unique")
    seen = set()
    for split_name, items in (("train", index.train), ("val", index.val), ("test", index.test)):
        for path, label in items:
            key = os.path.realpath(path)
            if key in seen:
                raise ValueError(f"Repeated image path in {split_name}: {path}")
            if not 0 <= label < len(index.classnames):
                raise ValueError(f"Invalid class id in {split_name}: {label}")
            seen.add(key)
    base, new = base_new_classes(len(index.classnames))
    base_names = [index.classnames[c] for c in base]
    new_names = [index.classnames[c] for c in new]
    train_b = _subset(index.train, base)
    val_b = _subset(index.val, base)
    test_b = _subset(index.test, base)
    test_n = _subset(index.test, new)

    train_sampled = sample_few_shot(
        train_b, shots, seed, num_classes=len(base), strict=strict_shots, classnames=base_names
    )
    val_sampled = sample_few_shot(
        val_b, min(shots, 4), seed, num_classes=len(base), strict=False, classnames=base_names
    )
    if strict_shots:
        val_counts = defaultdict(int)
        for _, y in val_sampled:
            val_counts[y] += 1
        test_b_counts = defaultdict(int)
        for _, y in test_b:
            test_b_counts[y] += 1
        test_n_counts = defaultdict(int)
        for _, y in test_n:
            test_n_counts[y] += 1
        for y, cname in enumerate(base_names):
            if val_counts[y] < 1:
                raise ValueError(f"Base class {y} ({cname!r}) has 0 validation images")
            if test_b_counts[y] < 1:
                raise ValueError(f"Base class {y} ({cname!r}) has 0 test images")
        for y, cname in enumerate(new_names):
            if test_n_counts[y] < 1:
                raise ValueError(f"New class {y} ({cname!r}) has 0 test images")

    task = Base2NewTask(
        dataset=index.name,
        shots=shots,
        seed=seed,
        base_classnames=base_names,
        new_classnames=new_names,
        train_base=train_sampled,
        # CoOp convention: validation uses min(K, 4) shots per class.
        val_base=val_sampled,
        test_base=test_b,
        test_new=test_n,
        split_source=index.split_source,
        meta={"strict_shots": strict_shots},
    )
    # Hard guarantee of the protocol: no new-class image is ever used for training/val.
    new_paths = {os.path.realpath(p) for p, _ in task.test_new}
    base_test_paths = {os.path.realpath(p) for p, _ in task.test_base}
    train_val_paths = {os.path.realpath(p) for p, _ in task.train_base + task.val_base}
    if new_paths & train_val_paths:
        raise ValueError("Leakage detected: new-class test image found in train/val")
    if base_test_paths & train_val_paths:
        raise ValueError("Leakage detected: base-class test image found in train/val")
    if new_paths & base_test_paths:
        raise ValueError("Leakage detected: image appears in both base and new test sets")
    return task


def harmonic_mean(a: float, b: float) -> float:
    return 0.0 if a + b == 0 else 2 * a * b / (a + b)
