"""Tests for weighted consistency loss, gradient isolation, and anti-leakage."""
from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from fsclip.engine import train_prompt
from fsclip.model import PromptCLIP, consistency_loss, total_loss
from fsclip.reliability import estimate_base_reliability
from fsclip.utils import set_seed
from tests.test_model import tiny_clip


class V2ModelAndEngineTests(unittest.TestCase):
    def test_weighted_consistency_hand_calculated_and_parity(self):
        # Hand-calculated Section 2.2 check:
        # w = [1/6, 1, 11/6], d = [0, 1, 2] -> weighted consistency = 14/9.
        # Construct unit vectors with cosine similarities [1, 0, -1] so d = 1 - cos = [0, 1, 2].
        frozen = torch.tensor([
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
        ], dtype=torch.float32)
        learned = torch.tensor([
            [1.0, 0.0],   # cos = 1 -> d = 0
            [0.0, 1.0],   # cos = 0 -> d = 1
            [-1.0, 0.0],  # cos = -1 -> d = 2
        ], dtype=torch.float32)
        w = torch.tensor([1.0 / 6.0, 1.0, 11.0 / 6.0], dtype=torch.float32)

        wc = consistency_loss(learned, frozen, class_weights=w)
        self.assertAlmostEqual(wc.item(), 14.0 / 9.0, delta=1e-6)

        # Total loss with uniform logits -> CE = ln(3), total = ln(3) + 8 * 14/9
        logits = torch.zeros(3, 3, dtype=torch.float32)
        labels = torch.tensor([0, 1, 2], dtype=torch.long)
        loss, ce, cons = total_loss(logits, labels, learned, frozen, lam=8.0, class_weights=w)
        self.assertAlmostEqual(ce.item(), math.log(3.0), delta=1e-6)
        self.assertAlmostEqual(cons.item(), 14.0 / 9.0, delta=1e-6)
        self.assertAlmostEqual(loss.item(), math.log(3.0) + 8.0 * (14.0 / 9.0), delta=1e-5)

    def test_all_one_weights_match_legacy_loss_and_gradients(self):
        torch.manual_seed(7)
        frozen = F.normalize(torch.randn(5, 16), dim=-1)
        x = F.normalize(torch.randn(6, 16), dim=-1)
        y = torch.tensor([0, 1, 2, 3, 4, 0], dtype=torch.long)

        l1 = F.normalize(torch.randn(5, 16), dim=-1).detach().requires_grad_(True)
        l2 = l1.detach().clone().requires_grad_(True)

        loss1, ce1, cons1 = total_loss(100.0 * (x @ l1.t()), y, l1, frozen, lam=8.0)
        loss1.backward()

        ones = torch.ones(5, dtype=torch.float32)
        loss2, ce2, cons2 = total_loss(100.0 * (x @ l2.t()), y, l2, frozen, lam=8.0, class_weights=ones)
        loss2.backward()

        torch.testing.assert_close(loss1, loss2, atol=1e-6, rtol=0)
        torch.testing.assert_close(ce1, ce2, atol=1e-6, rtol=0)
        torch.testing.assert_close(cons1, cons2, atol=1e-6, rtol=0)
        torch.testing.assert_close(l1.grad, l2.grad, atol=1e-6, rtol=0)

    def test_lambda_zero_recovers_pure_ce_loss_and_gradients(self):
        torch.manual_seed(11)
        frozen = F.normalize(torch.randn(4, 16), dim=-1)
        x = F.normalize(torch.randn(4, 16), dim=-1)
        y = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        w = torch.tensor([0.25, 0.75, 1.25, 1.75], dtype=torch.float32)

        l1 = F.normalize(torch.randn(4, 16), dim=-1).detach().requires_grad_(True)
        l2 = l1.detach().clone().requires_grad_(True)

        ce_only = F.cross_entropy(100.0 * (x @ l1.t()), y)
        ce_only.backward()

        loss, ce, _ = total_loss(100.0 * (x @ l2.t()), y, l2, frozen, lam=0.0, class_weights=w)
        loss.backward()

        torch.testing.assert_close(loss, ce_only, atol=1e-6, rtol=0)
        torch.testing.assert_close(l1.grad, l2.grad, atol=1e-6, rtol=0)

    def test_invalid_weights_rejected(self):
        learned = torch.eye(3)
        frozen = torch.eye(3)
        # Wrong length
        with self.assertRaises(ValueError):
            consistency_loss(learned, frozen, class_weights=torch.ones(2))
        # Wrong ndim
        with self.assertRaises(ValueError):
            consistency_loss(learned, frozen, class_weights=torch.ones(3, 1))
        # Negative weight
        with self.assertRaises(ValueError):
            consistency_loss(learned, frozen, class_weights=torch.tensor([-0.1, 1.5, 1.6]))
        # NaN / Inf weight
        with self.assertRaises(ValueError):
            consistency_loss(learned, frozen, class_weights=torch.tensor([float("nan"), 1.0, 1.0]))
        with self.assertRaises(ValueError):
            consistency_loss(learned, frozen, class_weights=torch.tensor([float("inf"), 1.0, 1.0]))
        # All-zero weights
        with self.assertRaises(ValueError):
            consistency_loss(learned, frozen, class_weights=torch.zeros(3))
        # Weights requiring grad rejected
        with self.assertRaises(ValueError):
            consistency_loss(learned, frozen, class_weights=torch.ones(3, requires_grad=True))

    def test_gradient_isolation_and_val_test_anti_leakage(self):
        clip_m = tiny_clip()
        names = ["rose", "iris", "daisy"]
        torch.manual_seed(99)
        train_x = F.normalize(torch.randn(6, 2, 16), dim=-1)
        train_y = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)

        # Two completely different validation sets (must not affect weights or trained ctx).
        val_a = (F.normalize(torch.randn(3, 16), dim=-1), torch.tensor([0, 1, 2]))
        val_b = (F.normalize(torch.randn(3, 16), dim=-1), torch.tensor([2, 0, 1]))

        def run_once(val_pair):
            set_seed(5)
            model = PromptCLIP(clip_m, "a photo of a {}.")
            anchors = model.frozen_text_features(names)
            self.assertFalse(anchors.requires_grad)
            est = estimate_base_reliability(train_x, train_y, anchors, eps=0.1)
            self.assertFalse(est.weights.requires_grad)
            stats = train_prompt(
                model,
                train_x,
                train_y,
                names,
                lam=8.0,
                epochs=3,
                device=torch.device("cpu"),
                batch_size=3,
                class_weights=est.weights,
                val=val_pair,
                log_every=1,
            )
            # Only ctx is trainable and receives gradients.
            self.assertEqual([n for n, p in model.named_parameters() if p.requires_grad],
                             ["prompt_learner.ctx"])
            self.assertTrue(all(p.grad is None for p in model.clip_model.parameters()))
            self.assertIsNone(anchors.grad)
            self.assertIsNone(est.weights.grad)
            return est.weights.clone(), model.prompt_learner.ctx.detach().clone(), stats

        w_a, ctx_a, st_a = run_once(val_a)
        w_b, ctx_b, st_b = run_once(val_b)
        w_none, ctx_none, _ = run_once(None)

        torch.testing.assert_close(w_a, w_b, atol=0, rtol=0)
        torch.testing.assert_close(ctx_a, ctx_b, atol=0, rtol=0)
        torch.testing.assert_close(ctx_a, ctx_none, atol=0, rtol=0)

        # History must contain both weighted_cons and unweighted_cons, plus ce, loss, acc, lr.
        for rec in st_a["history"]:
            for key in ("epoch", "lr", "loss", "ce", "cons", "weighted_cons", "unweighted_cons", "acc"):
                self.assertIn(key, rec)
                self.assertTrue(math.isfinite(rec[key]))


if __name__ == "__main__":
    unittest.main()
