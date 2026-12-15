"""End-to-end offline smoke regression and audit-tampering tests for V2."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import analyze_adaptive
import predict
import run_adaptive
from tests.test_model import tiny_clip


class V2PipelineAndAuditTests(unittest.TestCase):
    def test_smoke_end_to_end_resume_predict_and_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "smoke_run"

            # 1. Run full offline smoke across all 6 methods.
            run_adaptive.main([
                "--smoke", "--device", "cpu", "--out", str(out_dir),
            ])

            # Check all required raw artifacts exist.
            required = [
                "config.json", "environment.json", "support_manifest.csv",
                "train.log", "class_weights.csv", "history.csv",
                "predictions.csv", "timings.json",
            ]
            for name in required:
                self.assertTrue((out_dir / name).is_file(), f"Missing {name}")

            cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertTrue(cfg["is_smoke"])
            self.assertEqual(set(cfg["methods"]), {"zero", "coop", "fixed", "adaptive", "shuffled", "fusion"})

            # Checkpoints for all 4 trained methods x seeds must exist and carry V2 metadata.
            for seed in cfg["seeds"]:
                for meth in ("coop", "fixed", "adaptive", "shuffled"):
                    ckpt_path = out_dir / "checkpoints" / f"{meth}_seed{seed}.pt"
                    self.assertTrue(ckpt_path.is_file(), f"Missing {ckpt_path}")
                    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                    for k in ("ctx", "n_ctx", "ctx_init", "template", "backbone",
                              "dataset", "shots", "seed", "lam", "base_classnames",
                              "new_classnames", "method", "config_fingerprint", "weight_source"):
                        self.assertIn(k, ck)

            # 2. Resume with identical config must succeed without retraining and preserve results.
            pred_before = (out_dir / "predictions.csv").read_text(encoding="utf-8")
            run_adaptive.main([
                "--smoke", "--device", "cpu", "--out", str(out_dir),
            ])
            pred_after = (out_dir / "predictions.csv").read_text(encoding="utf-8")
            self.assertEqual(pred_before, pred_after)

            # 3. Run analyze_adaptive with --verify.
            analyze_adaptive.main([
                "--run", str(out_dir), "--bootstrap", "200", "--bootstrap-seed", "42", "--verify",
            ])
            for name in ("metrics.json", "paired_deltas.csv", "bootstrap.json",
                         "leave_one_class_out.csv", "report.md",
                         "fig_paired_hm.png", "fig_reliability_vs_base_delta.png",
                         "fig_base_new_tradeoff.png"):
                self.assertTrue((out_dir / name).is_file(), f"Missing {name}")

            # 4. Reload checkpoint and verify predict.py works on an unseen new-class image
            # without needing training data or class_weights.csv.
            ckpt_adaptive = out_dir / "checkpoints" / f"adaptive_seed{cfg['seeds'][0]}.pt"
            sample_img = out_dir / "_smoke_data" / "test_new_0_0.png"
            self.assertTrue(sample_img.is_file())
            from torchvision.transforms import ToTensor
            backbone = (tiny_clip(), ToTensor())
            cmd = ["predict.py", "--ckpt", str(ckpt_adaptive), "--images", str(sample_img),
                   "--classes", "new", "--device", "cpu", "--topk", "2"]
            with patch.object(predict, "load_clip", return_value=backbone), \
                    patch.object(sys, "argv", cmd), patch("builtins.print") as mock_print:
                predict.main()
            printed = " ".join(str(c.args) for c in mock_print.call_args_list)
            self.assertIn("adaptive", printed)
            self.assertIn("label space: new", printed)

            # 5. Audit tampering tests:
            # 5a. Deleting one method from one seed must fail audit.
            pred_rows = list(csv.DictReader((out_dir / "predictions.csv").open(encoding="utf-8")))
            bad_missing = Path(tmp) / "bad_missing"
            self._copy_run_files(out_dir, bad_missing)
            filtered = [r for r in pred_rows if not (int(r["seed"]) == cfg["seeds"][0] and r["method"] == "shuffled")]
            self._write_csv(bad_missing / "predictions.csv", list(pred_rows[0].keys()), filtered)
            with self.assertRaises(ValueError):
                analyze_adaptive.analyze_run(bad_missing, n_bootstrap=50, bootstrap_seed=42, verify=True)

            # 5b. Duplicating an image row must fail audit.
            bad_dup = Path(tmp) / "bad_dup"
            self._copy_run_files(out_dir, bad_dup)
            dup_rows = list(pred_rows) + [pred_rows[0]]
            self._write_csv(bad_dup / "predictions.csv", list(pred_rows[0].keys()), dup_rows)
            with self.assertRaises(ValueError):
                analyze_adaptive.analyze_run(bad_dup, n_bootstrap=50, bootstrap_seed=42, verify=True)

            # 5c. Tampering with metrics.json must fail verify_run.
            bad_metric = Path(tmp) / "bad_metric"
            self._copy_run_files(out_dir, bad_metric)
            m = json.loads((bad_metric / "metrics.json").read_text(encoding="utf-8"))
            m["per_seed"][0]["hm"] += 5.0
            (bad_metric / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                analyze_adaptive.verify_run(bad_metric)

            # 6. Formal mode must NOT fall back to synthetic when real data is missing.
            with self.assertRaises((FileNotFoundError, ValueError, RuntimeError)):
                run_adaptive.main([
                    "--dataset", "flowers102", "--split", "official",
                    "--shots", "4", "--seeds", "1", "--epochs", "1",
                    "--root", str(Path(tmp) / "nonexistent_data"),
                    "--no-download", "--device", "cpu",
                    "--out", str(Path(tmp) / "should_fail"),
                ])

    def test_checkpoint_save_reload_exact_prediction_parity(self):
        from fsclip.engine import predict_logits, train_prompt
        from fsclip.model import PromptCLIP
        from fsclip.utils import set_seed

        with tempfile.TemporaryDirectory() as tmp:
            clip_m = tiny_clip()
            names_base = ["rose", "iris"]
            names_new = ["daisy", "lily"]
            set_seed(13)
            model = PromptCLIP(clip_m, "a photo of a {}.")
            x_tr = torch.nn.functional.normalize(torch.randn(4, 2, 16), dim=-1)
            y_tr = torch.tensor([0, 0, 1, 1], dtype=torch.long)
            w = torch.tensor([0.5, 1.5], dtype=torch.float32)
            train_prompt(model, x_tr, y_tr, names_base, lam=8.0, epochs=2,
                         device=torch.device("cpu"), batch_size=2, class_weights=w)
            x_eval = torch.nn.functional.normalize(torch.randn(5, 16), dim=-1)
            with torch.no_grad():
                logits_before = predict_logits(model, x_eval, model.learned_text_features(names_new))

            ckpt = Path(tmp) / "adaptive_seed13.pt"
            torch.save({"ctx": model.prompt_learner.ctx.detach().cpu()}, ckpt)
            loaded = torch.load(ckpt, map_location="cpu", weights_only=True)

            model2 = PromptCLIP(clip_m, "a photo of a {}.")
            with torch.no_grad():
                model2.prompt_learner.ctx.copy_(loaded["ctx"])
                logits_after = predict_logits(model2, x_eval, model2.learned_text_features(names_new))

            torch.testing.assert_close(logits_before, logits_after, atol=0, rtol=0)
            self.assertEqual(logits_before.argmax(-1).tolist(), logits_after.argmax(-1).tolist())

    @staticmethod
    def _copy_run_files(src: Path, dst: Path) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        for p in src.iterdir():
            if p.is_file():
                (dst / p.name).write_bytes(p.read_bytes())

    @staticmethod
    def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    unittest.main()
