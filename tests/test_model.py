"""CPU tests with a small randomly initialised OpenAI CLIP. Never fetch weights."""
import math
import tempfile
import unittest
from pathlib import Path

import torch
from clip.model import CLIP
from PIL import Image
from torchvision.transforms import ToTensor

from fsclip.engine import accuracy, predict_topk, train_prompt
from fsclip.features import FeatureStore
from fsclip.model import PromptCLIP, total_loss


def tiny_clip():
    """Use real causal attention and a tiny vision transformer to test gradients."""
    torch.manual_seed(17)
    return CLIP(embed_dim=16, image_resolution=32, vision_layers=1, vision_width=64,
                vision_patch_size=16, context_length=77, vocab_size=49408,
                transformer_width=64, transformer_heads=1, transformer_layers=1
                ).float().eval().requires_grad_(False)


class ModelTests(unittest.TestCase):
    def test_consistency_math(self):
        learned = torch.eye(2)
        anchor = learned.flip(0)
        x, y = torch.zeros(2, 2), torch.tensor([0, 1])
        for lam in (0, 8):
            loss, ce, cons = total_loss(x, y, learned, anchor, lam)
            self.assertAlmostEqual(ce.item(), math.log(2), places=6)
            self.assertEqual(cons.item(), 1.0)
            self.assertAlmostEqual(loss.item(), math.log(2) + lam, places=5)
        self.assertEqual(total_loss(x, y, learned, learned, 8)[2].item(), 0.0)

    def test_prompt_update_and_topk(self):
        model = PromptCLIP(tiny_clip(), "a photo of a {}.")
        names = ["cat", "dog"]
        before = model.prompt_learner.ctx.detach().clone()
        self.assertEqual([n for n, p in model.named_parameters() if p.requires_grad],
                         ["prompt_learner.ctx"])
        x = torch.nn.functional.normalize(torch.randn(4, 2, 16), dim=-1)
        y = torch.tensor([0, 1, 0, 1])
        stats = train_prompt(model, x, y, names, lam=8, epochs=2,
                             device=torch.device("cpu"), batch_size=2)
        self.assertEqual(stats["steps"], 4)
        self.assertFalse(torch.equal(before, model.prompt_learner.ctx))
        self.assertTrue(all(p.grad is None for p in model.clip_model.parameters()))
        self.assertTrue(all(math.isfinite(h["loss"]) for h in stats["history"]))
        text = model.learned_text_features(["tulip", "rose"])
        torch.testing.assert_close(text.norm(dim=1), torch.ones(2))
        prob, idx = predict_topk(model, text, text, k=5)
        self.assertEqual(tuple(idx.shape), (2, 2))
        self.assertEqual(idx[:, 0].tolist(), [0, 1])
        torch.testing.assert_close(prob.sum(dim=1), torch.ones(2))
        self.assertEqual(accuracy(model, text, y[:2], text, bs=1), 100.0)

    def test_image_cache_roundtrip(self):
        with tempfile.TemporaryDirectory() as root:
            paths = [str(Path(root) / f"{c}.png") for c in ("red", "blue")]
            for path, color in zip(paths, ("red", "blue")):
                Image.new("RGB", (32, 32), color).save(path)
            store = FeatureStore(root, "tiny", "ViT-test", "eval")
            feats = store.get(paths, tiny_clip(), ToTensor(), "cpu", num_workers=0)
            self.assertEqual(tuple(feats.shape), (2, 16))
            torch.testing.assert_close(feats.norm(dim=1), torch.ones(2))
            reloaded = FeatureStore(root, "tiny", "ViT-test", "eval")
            cached = reloaded.get(paths[::-1], None, None, "cpu", num_workers=0)
            torch.testing.assert_close(cached, feats.flip(0))
