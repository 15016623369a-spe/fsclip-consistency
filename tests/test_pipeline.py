"""Exercise the public CLI functions on temporary images and a real, random tiny CLIP."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torchvision.transforms import ToTensor

import aggregate
import predict
import run_experiment
from fsclip.data import DatasetIndex
from tests.test_model import tiny_clip


class IntegrationTests(unittest.TestCase):
    def test_training_to_checkpoint_and_prediction(self):
        # Only replace external resources. Sampling, encoding, learning, selection,
        # serialization and prediction all run through the production functions.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            groups = []
            for split in ("train", "val", "test"):
                items = []
                for i, color in enumerate(("red", "blue", "green", "orange")):
                    path = root / f"{split}_{i}.png"
                    Image.new("RGB", (32, 32), color).save(path)
                    items.append((str(path), i))
                groups.append(items)
            index = DatasetIndex("flowers102", ["rose", "iris", "daisy", "lily"],
                                 *groups, split_source="synthetic_test_only")
            model = tiny_clip()
            backbone = (model, ToTensor())
            args = ["--dataset", "flowers102", "--shots", "1", "--seeds", "1",
                    "--lambdas", "0", "8", "--epochs", "2", "--n-views", "2",
                    "--device", "cpu", "--num-workers", "0", "--out", directory,
                    "--cache", str(root / "cache")]
            with patch.object(run_experiment, "load_clip", return_value=backbone), \
                    patch.object(run_experiment, "load_index", return_value=index):
                run_experiment.main(args)
            records = aggregate.load(str(root / "results"))
            self.assertEqual([r["method"] for r in records],
                             ["zeroshot_clip", "linear_probe", "coop", "ours"])
            main, ablation = aggregate.aggregate(records)
            self.assertEqual((len(main), len(ablation)), (4, 2))
            for r in ablation:
                self.assertTrue(0 <= r["hm"] <= 100)
            ckpt = root / "ckpt" / "flowers102_K1_seed1_lam8.pt"
            saved = torch.load(ckpt, map_location="cpu", weights_only=True)
            self.assertEqual(tuple(saved["ctx"].shape), (4, 64))
            self.assertEqual(saved["new_classnames"], ["daisy", "lily"])
            cmd = ["predict.py", "--ckpt", str(ckpt), "--images", groups[2][-1][0],
                   "--classes", "new", "--device", "cpu"]
            with patch.object(predict, "load_clip", return_value=backbone), \
                    patch.object(sys, "argv", cmd), patch("builtins.print") as output:
                predict.main()
            printed = " ".join(str(c.args) for c in output.call_args_list)
            for token in ("label space: new", "daisy", "lily"):
                self.assertIn(token, printed)
