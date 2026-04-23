import json
import sys
import tempfile
import unittest
from pathlib import Path

from render_study_commands import (
    DEFAULT_MANIFEST,
    REPO_ROOT,
    load_manifest,
    render_command,
)


class StudyManifestTest(unittest.TestCase):
    def test_default_manifest_resolves_relative_to_script(self):
        expected_manifest = REPO_ROOT / "configs" / "study_manifest.json"
        self.assertEqual(DEFAULT_MANIFEST, expected_manifest)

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

    def test_load_manifest_returns_all_runs_for_none_and_all_phase(self):
        payload = {
            "runs": [
                {"phase": "phase1", "run_name": "study_vgg_na_small_s1", "encoder_type": "vgg"},
                {"phase": "phase2", "run_name": "study_vit_partial_large_s1", "encoder_type": "vit"},
            ]
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "study_manifest.json"
            path.write_text(json.dumps(payload))

            all_runs_none = load_manifest(path, phase=None)
            all_runs_all = load_manifest(path, phase="all")

        self.assertEqual([run["run_name"] for run in all_runs_none], [run["run_name"] for run in payload["runs"]])
        self.assertEqual([run["run_name"] for run in all_runs_all], [run["run_name"] for run in payload["runs"]])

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

        self.assertTrue(command.startswith(f"{sys.executable} {REPO_ROOT / 'train.py'}"))
        self.assertIn("--encoder_type vit", command)
        self.assertIn("--vit_tune_strategy partial", command)
        self.assertIn("--vit_unfreeze_last_n 3", command)
        self.assertIn("--decoder_size_tag small", command)
        self.assertIn("--lr_backbone 1e-05", command)
        self.assertIn("--output_name study_vit_partial_small_s1", command)

    def test_load_manifest_returns_phase1_vit_extension_runs(self):
        payload = {
            "runs": [
                {"phase": "phase1", "run_name": "study_vgg_na_small_s1", "encoder_type": "vgg"},
                {"phase": "phase1_vit_extension", "run_name": "study_vit_full_small_s2", "encoder_type": "vit"},
                {"phase": "phase1_vgg_extension", "run_name": "study_vgg_na_small_s2", "encoder_type": "vgg"},
                {"phase": "phase2", "run_name": "study_vit_full_large_s1", "encoder_type": "vit"},
            ]
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "study_manifest.json"
            path.write_text(json.dumps(payload))

            extension_runs = load_manifest(path, phase="phase1_vit_extension")

        self.assertEqual([run["run_name"] for run in extension_runs], ["study_vit_full_small_s2"])

    def test_load_manifest_returns_phase1_vgg_extension_runs(self):
        payload = {
            "runs": [
                {"phase": "phase1", "run_name": "study_vgg_na_small_s1", "encoder_type": "vgg"},
                {"phase": "phase1_vit_extension", "run_name": "study_vit_full_small_s2", "encoder_type": "vit"},
                {"phase": "phase1_vgg_extension", "run_name": "study_vgg_na_small_s2", "encoder_type": "vgg"},
                {"phase": "phase2", "run_name": "study_vit_full_large_s1", "encoder_type": "vit"},
            ]
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "study_manifest.json"
            path.write_text(json.dumps(payload))

            extension_runs = load_manifest(path, phase="phase1_vgg_extension")

        self.assertEqual([run["run_name"] for run in extension_runs], ["study_vgg_na_small_s2"])

    def test_default_manifest_includes_phase3_min_extension_runs(self):
        extension_runs = load_manifest(DEFAULT_MANIFEST, phase="phase3_min_extension")

        self.assertEqual(
            [run["run_name"] for run in extension_runs],
            [
                "study_vit_partial_large_s1",
                "study_vit_partial_large_s2",
                "study_vit_partial_large_s3",
            ],
        )

    def test_render_command_omits_vit_flags_for_vgg_run(self):
        run = {
            "run_name": "study_vgg_na_small_s1",
            "encoder_type": "vgg",
            "vit_tune_strategy": "na",
            "vit_unfreeze_last_n": 0,
            "decoder_size_tag": "small",
            "embed_dim": 128,
            "num_layers": 2,
            "num_heads": 4,
            "epochs": 15,
            "batch_size": 64,
            "seed": 1,
            "lr_decoder": 1e-3,
            "lr_backbone": 1e-3,
            "image_cache_dir": "data/Flicker8k_Dataset",
        }

        command = render_command(run)

        self.assertIn("--encoder_type vgg", command)
        self.assertNotIn("--vit_tune_strategy", command)
        self.assertNotIn("--vit_unfreeze_last_n", command)


if __name__ == "__main__":
    unittest.main()
