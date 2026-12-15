"""Tests for strict V2 split/shot validation and deterministic per-image feature caching."""
from __future__ import annotations

import json
import os
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import ToTensor

from fsclip import data as D
from fsclip.features import FeatureStore
from tests.test_data import _fake_flowers
from tests.test_model import tiny_clip


class V2DataAndFeaturesTests(unittest.TestCase):
    def test_official_split_ignores_zhou_json_and_strict_k_rejects_shortage(self):
        with tempfile.TemporaryDirectory() as root:
            d = _fake_flowers(root, per_split=10)
            # Place a Zhou split JSON in the dataset folder; split="official" must NOT switch to it.
            js = {
                s: [[f"image_{i + 1:05d}.jpg", i % 102, f"zhou_{i % 102}"] for i in range(102)]
                for s in ("train", "val", "test")
            }
            with open(os.path.join(d, "split_zhou_OxfordFlowers.json"), "w", encoding="utf-8") as f:
                json.dump(js, f)

            idx_auto = D.load_index("flowers102", root, download=False, split="auto")
            self.assertEqual(idx_auto.split_source, "coop_zhou")

            idx_off = D.load_index("flowers102", root, download=False, split="official")
            self.assertEqual(idx_off.split_source, "oxford_official")
            self.assertEqual(idx_off.classnames[0], "pink primrose")

            # K=4 succeeds strictly because each class has 10 train images.
            task_k4 = D.build_task(idx_off, shots=4, seed=1, strict_shots=True)
            self.assertEqual(len(task_k4.train_base), 51 * 4)

            # K=16 must explicitly raise ValueError because official Flowers102 has only 10/class.
            with self.assertRaisesRegex(ValueError, "fewer than|insufficient|K=16|shots"):
                D.build_task(idx_off, shots=16, seed=1, strict_shots=True)

    def test_deterministic_augmentation_order_and_cache_invariance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "imgs"
            img_dir.mkdir()
            paths = []
            for idx in range(4):
                p = img_dir / f"img_{idx:03d}.png"
                # Non-uniform textured image so crop/flip differences are clearly detectable.
                arr = np.zeros((48, 48, 3), dtype=np.uint8)
                arr[:, :, 0] = np.arange(48)[:, None] * 5
                arr[:, :, 1] = np.arange(48)[None, :] * 5
                arr[:, :, 2] = (idx * 60) % 255
                Image.fromarray(arr).save(p)
                paths.append(str(p))

            model = tiny_clip()

            # Snapshot global RNG before encoding.
            random.seed(77)
            np.random.seed(77)
            torch.manual_seed(77)
            py_state = random.getstate()
            np_state = np.random.get_state()
            th_state = torch.get_rng_state()

            # Order A: [0, 1, 2, 3] cold start
            s_a = FeatureStore(
                str(root / "cache_a"), "tiny", "tiny-clip", "train",
                n_views=4, aug_seed=0, strict_v2=True, data_root=str(root),
            )
            f_a = s_a.get(paths, model, ToTensor(), "cpu", num_workers=0)

            # Global RNG states must be preserved by deterministic augmentation.
            self.assertEqual(random.getstate(), py_state)
            self.assertTrue(np.array_equal(np.random.get_state()[1], np_state[1]))
            self.assertTrue(torch.equal(torch.get_rng_state(), th_state))

            # Order B: reversed [3, 2, 1, 0] in a completely fresh cache dir
            s_b = FeatureStore(
                str(root / "cache_b"), "tiny", "tiny-clip", "train",
                n_views=4, aug_seed=0, strict_v2=True, data_root=str(root),
            )
            f_b = s_b.get(paths[::-1], model, ToTensor(), "cpu", num_workers=0)
            torch.testing.assert_close(f_b.flip(0), f_a, atol=1e-6, rtol=0)

            # Warm cache: encode subset [2, 0] first, then request full [0, 1, 2, 3].
            s_c = FeatureStore(
                str(root / "cache_c"), "tiny", "tiny-clip", "train",
                n_views=4, aug_seed=0, strict_v2=True, data_root=str(root),
            )
            _ = s_c.get([paths[2], paths[0]], model, ToTensor(), "cpu", num_workers=0)
            self.assertEqual(s_c.last_stats["n_encoded"], 2)
            s_c_reload = FeatureStore(
                str(root / "cache_c"), "tiny", "tiny-clip", "train",
                n_views=4, aug_seed=0, strict_v2=True, data_root=str(root),
            )
            f_c = s_c_reload.get(paths, model, ToTensor(), "cpu", num_workers=0)
            self.assertEqual(s_c_reload.last_stats["n_hits"], 2)
            self.assertEqual(s_c_reload.last_stats["n_encoded"], 2)
            torch.testing.assert_close(f_c, f_a, atol=1e-6, rtol=0)

            # Different aug_seed must create a separate cache file (key isolation).
            s_d = FeatureStore(
                str(root / "cache_a"), "tiny", "tiny-clip", "train",
                n_views=4, aug_seed=99, strict_v2=True, data_root=str(root),
            )
            self.assertNotEqual(s_d.path, s_a.path)

    def test_v2_cache_rejects_unverified_or_corrupted_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = FeatureStore(
                tmp, "tiny", "tiny-clip", "eval",
                n_views=1, aug_seed=0, strict_v2=True,
            )
            # Write an unverified legacy dict (no "meta" key) at the v2 path.
            torch.save({"img.png": torch.ones(1, 16)}, s.path)
            with self.assertRaises(ValueError):
                FeatureStore(
                    tmp, "tiny", "tiny-clip", "eval",
                    n_views=1, aug_seed=0, strict_v2=True,
                )


if __name__ == "__main__":
    unittest.main()
