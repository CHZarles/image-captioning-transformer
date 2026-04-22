import json
import tempfile
import unittest
from pathlib import Path

from render_study_commands import load_manifest, render_command


class StudyManifestTest(unittest.TestCase):
    def test_load_manifest_returns_runs_for_requested_phase(self):
        payload = {
            "runs": [
                {"phase": "phase1", "run_name": "study_vgg_na_small_s1", "encoder_type": "vgg"},
                {"phase": "phase2", "run_name": "study_vit_partial_large_s1", "encoder_type": "vit"},
            ]
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "study_manifest.json"
            path.write_text(json.dumps(payload))

            phase1_runs = load_manifest(path, phase="phase1")

        self.assertEqual(len(phase1_runs), 1)
        self.assertEqual(phase1_runs[0]["run_name"], "study_vgg_na_small_s1")

    def test_render_command_formats_vit_run(self):
        run = {
            "run_name": "study_vit_partial_small_s1",
            "encoder_type": "vit",
            "vit_tune_strategy": "partial",
            "vit_unfreeze_last_n": 3,
            "decoder_size_tag": "small",
            "embed_dim": 128,
            "num_layers": 2,
            "num_heads": 4,
            "epochs": 15,
            "batch_size": 16,
            "seed": 1,
            "lr_decoder": 1e-3,
            "lr_backbone": 1e-5,
            "image_cache_dir": "data/Flicker8k_Dataset",
        }

        command = render_command(run)

        self.assertTrue(command.startswith("/home/charles/miniconda3/bin/python train.py"))
        self.assertIn("--encoder_type vit", command)
        self.assertIn("--vit_tune_strategy partial", command)
        self.assertIn("--vit_unfreeze_last_n 3", command)
        self.assertIn("--decoder_size_tag small", command)
        self.assertIn("--lr_backbone 1e-05", command)
        self.assertIn("--output_name study_vit_partial_small_s1", command)


if __name__ == "__main__":
    unittest.main()
