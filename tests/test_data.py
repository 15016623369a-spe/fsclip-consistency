"""Torch-free tests of the split / few-shot logic on synthetic dataset folders.
Run: python -m pytest -q tests   (or: python tests/test_data.py)"""
import json
import os
import sys
import tempfile

import numpy as np
from scipy.io import savemat

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fsclip import data as D  # noqa: E402


def _fake_flowers(root, per_split=5):
    d = os.path.join(root, "flowers-102")
    os.makedirs(os.path.join(d, "jpg"))
    labels, trn, val, tst = [], [], [], []
    i = 1
    for c in range(102):
        for s, lst in ((0, trn), (1, val), (2, tst)):
            for _ in range(per_split):
                labels.append(c + 1)
                lst.append(i)
                i += 1
    savemat(os.path.join(d, "imagelabels.mat"), {"labels": np.array([labels])})
    savemat(os.path.join(d, "setid.mat"), {"trnid": np.array([trn]), "valid": np.array([val]),
                                          "tstid": np.array([tst])})
    return d


def _fake_pets(root, per_cls=10):
    d = os.path.join(root, "oxford-iiit-pet")
    os.makedirs(os.path.join(d, "annotations"))
    names = ["Abyssinian", "american_bulldog"] + [f"breed{c}_x" for c in range(35)]
    with open(os.path.join(d, "annotations", "trainval.txt"), "w") as f1, \
            open(os.path.join(d, "annotations", "test.txt"), "w") as f2:
        for c, n in enumerate(names):
            for j in range(per_cls):
                (f1 if j < per_cls // 2 else f2).write(f"{n}_{j} {c + 1} 1 1\n")
    return d


def test_flowers_official_and_base_new():
    with tempfile.TemporaryDirectory() as r:
        _fake_flowers(r)
        idx = D.index_flowers102(r)
        assert idx.split_source == "oxford_official"
        assert len(idx.classnames) == 102 and idx.classnames[0] == "pink primrose"
        assert idx.train[0][0].endswith("image_00001.jpg") and idx.train[0][1] == 0
        for K in (1, 4, 8):
            t = D.build_task(idx, K, seed=1)
            assert len(t.base_classnames) == 51 and len(t.new_classnames) == 51
            assert t.base_classnames[0] == "pink primrose" and t.new_classnames[0] == idx.classnames[51]
            assert len(t.train_base) == 51 * min(K, 5)
            assert len(t.val_base) == 51 * min(K, 4)
            assert all(0 <= y < 51 for _, y in t.train_base + t.val_base + t.test_base + t.test_new)
            assert len(t.test_base) == len(t.test_new) == 51 * 5
            # base/new test images are disjoint
            assert not {p for p, _ in t.test_base} & {p for p, _ in t.test_new}


def test_seed_determinism_and_difference():
    with tempfile.TemporaryDirectory() as r:
        _fake_flowers(r, per_split=10)
        idx = D.index_flowers102(r)
        a, b, c = D.build_task(idx, 4, 1), D.build_task(idx, 4, 1), D.build_task(idx, 4, 2)
        assert a.train_base == b.train_base
        assert a.train_base != c.train_base


def test_pets_official_split():
    with tempfile.TemporaryDirectory() as r:
        _fake_pets(r)
        idx = D.index_pets(r)
        assert len(idx.classnames) == 37
        assert idx.classnames[:2] == ["abyssinian", "american bulldog"]
        assert len(idx.train) + len(idx.val) == 37 * 5 and len(idx.test) == 37 * 5
        assert not {p for p, _ in idx.train} & {p for p, _ in idx.val}
        t = D.build_task(idx, 4, 1)
        assert len(t.base_classnames) == 19 and len(t.new_classnames) == 18


def test_zhou_split_preferred():
    with tempfile.TemporaryDirectory() as r:
        d = _fake_pets(r)
        js = {s: [[f"a_{i}.jpg", i % 37, f"cls{i % 37}"] for i in range(74)] for s in ("train", "val", "test")}
        json.dump(js, open(os.path.join(d, "split_zhou_OxfordPets.json"), "w"))
        idx = D.index_pets(r)
        assert idx.split_source == "coop_zhou" and idx.classnames[3] == "cls3"
        assert idx.train[0][0] == os.path.join(d, "images", "a_0.jpg")


def test_harmonic_mean():
    assert abs(D.harmonic_mean(80, 60) - 68.5714) < 1e-3 and D.harmonic_mean(0, 0) == 0


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
