"""Unit tests for base-class reliability estimation, weighting, and shuffling."""
from __future__ import annotations

import math
import random
import unittest

import numpy as np
import torch

from fsclip.reliability import (
    compute_class_weights,
    estimate_base_reliability,
    shuffle_class_weights,
)


class ReliabilityTests(unittest.TestCase):
    def test_original_image_counting_and_view_duplication_invariance(self):
        # 2 classes, 4 original images per class, 8 views each -> must count 4 per class, not 32.
        anchors = torch.eye(2, dtype=torch.float32)
        # Class 0: 3 correct, 1 wrong; Class 1: 4 correct, 0 wrong.
        vecs = [
            anchors[0], anchors[0], anchors[0], anchors[1],  # y=0
            anchors[1], anchors[1], anchors[1], anchors[1],  # y=1
        ]
        x_8 = torch.stack(vecs).unsqueeze(1).repeat(1, 8, 1)  # [8, 8, 2]
        y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)

        est_8 = estimate_base_reliability(x_8, y, anchors, eps=0.1)
        self.assertEqual(est_8.counts.tolist(), [4, 4])
        self.assertEqual(est_8.hits.tolist(), [3, 4])
        torch.testing.assert_close(est_8.reliability, torch.tensor([0.75, 1.0]))

        # Duplicating all views (8 -> 16 views) must not alter counts, hits, or weights.
        x_16 = torch.cat([x_8, x_8], dim=1)
        est_16 = estimate_base_reliability(x_16, y, anchors, eps=0.1)
        self.assertEqual(est_16.counts.tolist(), [4, 4])
        self.assertEqual(est_16.hits.tolist(), [3, 4])
        torch.testing.assert_close(est_16.weights, est_8.weights, atol=1e-6, rtol=0)

        # Single-view [N, D] input must be handled as V=1.
        est_1 = estimate_base_reliability(torch.stack(vecs), y, anchors, eps=0.1)
        torch.testing.assert_close(est_1.weights, est_8.weights, atol=1e-6, rtol=0)

    def test_mean_similarity_differs_from_majority_vote(self):
        # 2 orthogonal anchors. Construct 1 image of class 1 with 3 views:
        # Views 0 and 1 slightly favor class 0 (cos ~ 0.72 vs 0.69),
        # View 2 strongly favors class 1 (cos = 0.0 vs 1.0).
        # Majority vote over views -> class 0 (2 vs 1),
        # Mean cosine similarity across views -> class 1 (mean: ~0.48 vs ~0.80).
        anchors = torch.eye(2, dtype=torch.float32)
        v_weak_0 = torch.tensor([0.72, 0.69], dtype=torch.float32)
        v_strong_1 = torch.tensor([0.0, 1.0], dtype=torch.float32)
        img_cls0 = torch.stack([anchors[0], anchors[0], anchors[0]])
        img_cls1 = torch.stack([v_weak_0, v_weak_0, v_strong_1])
        x = torch.stack([img_cls0, img_cls1])  # [2, 3, 2]
        y = torch.tensor([0, 1], dtype=torch.long)

        # Verify majority vote indeed chooses class 0 for img_cls1.
        v_norm = img_cls1 / img_cls1.norm(dim=-1, keepdim=True)
        per_view_preds = (v_norm @ anchors.t()).argmax(dim=-1).tolist()
        self.assertEqual(per_view_preds, [0, 0, 1])

        # Verify mean-similarity decision chooses class 1 (hit for class 1).
        est = estimate_base_reliability(x, y, anchors, eps=0.1)
        self.assertEqual(est.image_preds.tolist(), [0, 1])
        self.assertEqual(est.hits.tolist(), [1, 1])

    def test_tie_breaking_uses_first_class_index(self):
        anchors = torch.eye(3, dtype=torch.float32)
        # Equal similarity to classes 0 and 1 (both 1/sqrt(2)), 0 to class 2.
        tie_vec = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)
        x = torch.stack([tie_vec, anchors[1], anchors[2]])  # [3, 3]
        y = torch.tensor([0, 1, 2], dtype=torch.long)
        est = estimate_base_reliability(x, y, anchors, eps=0.1)
        self.assertEqual(est.image_preds[0].item(), 0)

    def test_hand_calculated_weights_and_equal_reliability(self):
        # Section 2.2 hand-calculated check: 3 classes, 4 images each, hits=[0, 2, 4], eps=0.1.
        anchors = torch.eye(3, dtype=torch.float32)
        feats, labels = [], []
        # Class 0: 0 hits (all point to class 1)
        for _ in range(4):
            feats.append(anchors[1])
            labels.append(0)
        # Class 1: 2 hits, 2 misses
        for i in range(4):
            feats.append(anchors[1] if i < 2 else anchors[2])
            labels.append(1)
        # Class 2: 4 hits
        for _ in range(4):
            feats.append(anchors[2])
            labels.append(2)

        est = estimate_base_reliability(torch.stack(feats), torch.tensor(labels), anchors, eps=0.1)
        self.assertEqual(est.counts.tolist(), [4, 4, 4])
        self.assertEqual(est.hits.tolist(), [0, 2, 4])
        torch.testing.assert_close(est.reliability, torch.tensor([0.0, 0.5, 1.0]), atol=1e-6, rtol=0)
        expected_w = torch.tensor([1.0 / 6.0, 1.0, 11.0 / 6.0], dtype=torch.float32)
        torch.testing.assert_close(est.weights, expected_w, atol=1e-6, rtol=0)
        self.assertAlmostEqual(est.weights.mean().item(), 1.0, places=6)
        self.assertFalse(est.all_weights_equal)
        self.assertFalse(est.weights.requires_grad)

        # Equal reliabilities (including all 0 hits) must yield all-1 weights.
        for r_val in (0.0, 0.5, 1.0):
            r = torch.full((4,), r_val, dtype=torch.float32)
            raw, w, all_eq = compute_class_weights(r, eps=0.1)
            torch.testing.assert_close(w, torch.ones(4), atol=1e-6, rtol=0)
            self.assertTrue(all_eq)

    def test_shuffle_determinism_multiset_and_rng_isolation(self):
        weights = torch.tensor([1.0 / 6.0, 1.0, 11.0 / 6.0, 0.5, 1.5], dtype=torch.float32)

        # Snapshot global RNG states before shuffling.
        random.seed(123)
        np.random.seed(123)
        torch.manual_seed(123)
        py_before = random.getstate()
        np_before = np.random.get_state()
        th_before = torch.get_rng_state()

        s1 = shuffle_class_weights(weights, seed=1)
        s2 = shuffle_class_weights(weights, seed=1)
        s_other = shuffle_class_weights(weights, seed=2)

        # Global RNG states must be untouched by shuffling.
        self.assertEqual(random.getstate(), py_before)
        self.assertTrue(np.array_equal(np.random.get_state()[1], np_before[1]))
        self.assertTrue(torch.equal(torch.get_rng_state(), th_before))

        # Determinism for same seed & dedicated seed 10000 + seed.
        self.assertEqual(s1.shuffle_seed, 10001)
        self.assertEqual(s1.permutation, s2.permutation)
        torch.testing.assert_close(s1.weights, s2.weights)
        self.assertEqual(s_other.shuffle_seed, 10002)

        # Exact multiset preservation and bijection.
        self.assertEqual(sorted(s1.permutation), list(range(len(weights))))
        torch.testing.assert_close(torch.sort(s1.weights).values, torch.sort(weights).values)
        self.assertFalse(s1.weights.requires_grad)
        for dst, src in enumerate(s1.permutation):
            self.assertAlmostEqual(s1.weights[dst].item(), weights[src].item(), places=6)

    def test_error_inputs_rejected(self):
        anchors = torch.eye(3, dtype=torch.float32)
        x_ok = torch.stack([anchors[0], anchors[1], anchors[2]]).unsqueeze(1)  # [3, 1, 3]
        y_ok = torch.tensor([0, 1, 2], dtype=torch.long)

        # Missing class (class 2 absent)
        with self.assertRaises(ValueError):
            estimate_base_reliability(x_ok, torch.tensor([0, 1, 1]), anchors, eps=0.1)

        # Label out of bounds
        with self.assertRaises(ValueError):
            estimate_base_reliability(x_ok, torch.tensor([0, 1, 3]), anchors, eps=0.1)
        with self.assertRaises(ValueError):
            estimate_base_reliability(x_ok, torch.tensor([-1, 1, 2]), anchors, eps=0.1)

        # Invalid eps
        for bad_eps in (0.0, -0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                estimate_base_reliability(x_ok, y_ok, anchors, eps=bad_eps)

        # Empty views / empty samples
        with self.assertRaises(ValueError):
            estimate_base_reliability(torch.empty(3, 0, 3), y_ok, anchors, eps=0.1)
        with self.assertRaises(ValueError):
            estimate_base_reliability(torch.empty(0, 1, 3), torch.empty(0, dtype=torch.long), anchors, eps=0.1)

        # NaN in features or anchors
        x_nan = x_ok.clone()
        x_nan[0, 0, 0] = math.nan
        with self.assertRaises(ValueError):
            estimate_base_reliability(x_nan, y_ok, anchors, eps=0.1)

        a_nan = anchors.clone()
        a_nan[1, 1] = float("inf")
        with self.assertRaises(ValueError):
            estimate_base_reliability(x_ok, y_ok, a_nan, eps=0.1)

        # Zero-norm feature vector
        x_zero = x_ok.clone()
        x_zero[0] = 0.0
        with self.assertRaises(ValueError):
            estimate_base_reliability(x_zero, y_ok, anchors, eps=0.1)


if __name__ == "__main__":
    unittest.main()
