import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from summarize_study import collect_rows, main, summarize_rows, write_outputs


class SummarizeStudyTest(unittest.TestCase):
    def test_collect_rows_reads_only_study_runs_with_required_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            outputs_dir = Path(tmpdir)

            valid_run = outputs_dir / "study_vit_partial_small_s1"
            valid_run.mkdir()
            (valid_run / "run_metadata.json").write_text(
                json.dumps(
                    {
                        "run_name": "study_vit_partial_small_s1",
                        "encoder_type": "vit",
                        "vit_tune_strategy": "partial",
                        "decoder_size_tag": "small",
                        "seed": 1,
                        "mean_epoch_time_sec": 12.0,
                        "peak_gpu_memory_mb": 2048.0,
                    }
                )
            )
            (valid_run / "test_results.json").write_text(
                json.dumps({"bleu1": 30.0, "bleu2": 18.0, "bleu3": 12.0, "bleu4": 8.0})
            )

            missing_results = outputs_dir / "study_vit_partial_small_s2"
            missing_results.mkdir()
            (missing_results / "run_metadata.json").write_text(
                json.dumps({"run_name": "study_vit_partial_small_s2"})
            )

            not_study = outputs_dir / "baseline_vgg_small"
            not_study.mkdir()
            (not_study / "run_metadata.json").write_text(json.dumps({"run_name": "baseline_vgg_small"}))
            (not_study / "test_results.json").write_text(json.dumps({"bleu4": 1.0}))

            rows = collect_rows(outputs_dir)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["run_name"], "study_vit_partial_small_s1")
        self.assertEqual(rows[0]["bleu4"], 8.0)

    def test_summarize_rows_groups_and_computes_population_std(self):
        rows = [
            {
                "run_name": "study_vit_partial_small_s1",
                "encoder_type": "vit",
                "vit_tune_strategy": "partial",
                "decoder_size_tag": "small",
                "seed": 1,
                "bleu4": 8.0,
                "mean_epoch_time_sec": 12.0,
                "peak_gpu_memory_mb": 2048.0,
            },
            {
                "run_name": "study_vit_partial_small_s2",
                "encoder_type": "vit",
                "vit_tune_strategy": "partial",
                "decoder_size_tag": "small",
                "seed": 2,
                "bleu4": 9.0,
                "mean_epoch_time_sec": 14.0,
                "peak_gpu_memory_mb": 2050.0,
            },
            {
                "run_name": "study_vgg_na_small_s1",
                "encoder_type": "vgg",
                "vit_tune_strategy": "na",
                "decoder_size_tag": "small",
                "seed": 1,
                "bleu4": 6.0,
                "mean_epoch_time_sec": 10.0,
                "peak_gpu_memory_mb": 1024.0,
            },
        ]

        summary = summarize_rows(rows)

        self.assertEqual(len(summary), 2)
        self.assertEqual(summary[0]["encoder_type"], "vit")
        self.assertEqual(summary[0]["mean_bleu4"], 8.5)
        self.assertAlmostEqual(summary[0]["std_bleu4"], 0.5)
        self.assertEqual(summary[0]["mean_epoch_time_sec"], 13.0)
        self.assertEqual(summary[0]["mean_peak_gpu_memory_mb"], 2049.0)
        self.assertEqual(summary[0]["num_seeds"], 2)
        self.assertEqual(summary[1]["encoder_type"], "vgg")

    def test_write_outputs_creates_csv_files_and_plots(self):
        rows = [
            {
                "run_name": "study_vgg_na_small_s1",
                "encoder_type": "vgg",
                "vit_tune_strategy": "na",
                "decoder_size_tag": "small",
                "seed": 1,
                "bleu1": 27.0,
                "bleu2": 14.0,
                "bleu3": 8.0,
                "bleu4": 6.0,
                "mean_epoch_time_sec": 10.0,
                "peak_gpu_memory_mb": 1024.0,
            }
        ]
        summary_rows = [
            {
                "encoder_type": "vgg",
                "vit_tune_strategy": "na",
                "decoder_size_tag": "small",
                "num_seeds": 1,
                "mean_bleu4": 6.0,
                "std_bleu4": 0.0,
                "mean_epoch_time_sec": 10.0,
                "mean_peak_gpu_memory_mb": 1024.0,
            }
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            write_outputs(rows, summary_rows, output_dir)

            self.assertTrue((output_dir / "study_runs.csv").exists())
            self.assertTrue((output_dir / "study_summary.csv").exists())
            self.assertTrue((output_dir / "bleu4_vs_epoch_time.png").exists())
            self.assertTrue((output_dir / "bleu4_vs_peak_memory.png").exists())

            with (output_dir / "study_runs.csv").open(newline="") as fp:
                run_rows = list(csv.DictReader(fp))
            with (output_dir / "study_summary.csv").open(newline="") as fp:
                summary_csv_rows = list(csv.DictReader(fp))

        self.assertEqual(len(run_rows), 1)
        self.assertEqual(run_rows[0]["run_name"], "study_vgg_na_small_s1")
        self.assertEqual(len(summary_csv_rows), 1)
        self.assertEqual(summary_csv_rows[0]["encoder_type"], "vgg")

    def test_main_exits_with_clear_message_when_no_study_runs_found(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            outputs_dir = Path(tmpdir) / "outputs"
            outputs_dir.mkdir()
            summary_dir = Path(tmpdir) / "summary"

            with patch(
                "sys.argv",
                [
                    "summarize_study.py",
                    "--outputs_dir",
                    str(outputs_dir),
                    "--summary_dir",
                    str(summary_dir),
                ],
            ):
                with self.assertRaises(SystemExit) as exc:
                    main()

        self.assertEqual(
            str(exc.exception),
            "No study_* runs with run_metadata.json and test_results.json were found",
        )


if __name__ == "__main__":
    unittest.main()
