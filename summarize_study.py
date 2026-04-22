import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def collect_rows(outputs_dir):
    rows = []
    for run_dir in sorted(Path(outputs_dir).glob("study_*")):
        if not run_dir.is_dir():
            continue

        metadata_path = run_dir / "run_metadata.json"
        results_path = run_dir / "test_results.json"
        if not metadata_path.exists() or not results_path.exists():
            continue

        metadata = json.loads(metadata_path.read_text())
        results = json.loads(results_path.read_text())
        rows.append({**metadata, **results})

    return rows


def summarize_rows(rows):
    grouped_rows = defaultdict(list)
    for row in rows:
        key = (row["encoder_type"], row["vit_tune_strategy"], row["decoder_size_tag"])
        grouped_rows[key].append(row)

    summary_rows = []
    for (encoder_type, vit_tune_strategy, decoder_size_tag), items in grouped_rows.items():
        bleu4_values = [item["bleu4"] for item in items]
        epoch_times = [item["mean_epoch_time_sec"] for item in items]
        peak_memories = [item["peak_gpu_memory_mb"] for item in items]

        mean_bleu4 = sum(bleu4_values) / len(bleu4_values)
        mean_epoch_time = sum(epoch_times) / len(epoch_times)
        mean_peak_memory = sum(peak_memories) / len(peak_memories)
        variance = sum((value - mean_bleu4) ** 2 for value in bleu4_values) / len(bleu4_values)

        summary_rows.append(
            {
                "encoder_type": encoder_type,
                "vit_tune_strategy": vit_tune_strategy,
                "decoder_size_tag": decoder_size_tag,
                "num_seeds": len(items),
                "mean_bleu4": mean_bleu4,
                "std_bleu4": variance ** 0.5,
                "mean_epoch_time_sec": mean_epoch_time,
                "mean_peak_gpu_memory_mb": mean_peak_memory,
            }
        )

    return sorted(summary_rows, key=lambda row: row["mean_bleu4"], reverse=True)


def _write_csv(path, rows, fieldnames):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_scatter_plot(summary_rows, x_key, xlabel, output_path):
    plt.figure(figsize=(7, 5))
    x_values = [row[x_key] for row in summary_rows]
    y_values = [row["mean_bleu4"] for row in summary_rows]
    plt.scatter(x_values, y_values)

    for row in summary_rows:
        label = f"{row['encoder_type']}-{row['vit_tune_strategy']}-{row['decoder_size_tag']}"
        plt.annotate(label, (row[x_key], row["mean_bleu4"]))

    plt.xlabel(xlabel)
    plt.ylabel("Mean BLEU-4")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def write_outputs(rows, summary_rows, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(output_dir / "study_runs.csv", rows, fieldnames=sorted(rows[0].keys()))
    _write_csv(output_dir / "study_summary.csv", summary_rows, fieldnames=list(summary_rows[0].keys()))

    _write_scatter_plot(
        summary_rows,
        x_key="mean_epoch_time_sec",
        xlabel="Mean Epoch Time (sec)",
        output_path=output_dir / "bleu4_vs_epoch_time.png",
    )
    _write_scatter_plot(
        summary_rows,
        x_key="mean_peak_gpu_memory_mb",
        xlabel="Mean Peak GPU Memory (MB)",
        output_path=output_dir / "bleu4_vs_peak_memory.png",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_dir", default="outputs")
    parser.add_argument("--summary_dir", default="outputs/study_summary")
    args = parser.parse_args()

    rows = collect_rows(args.outputs_dir)
    if not rows:
        raise SystemExit("No study_* runs with run_metadata.json and test_results.json were found")

    summary_rows = summarize_rows(rows)
    write_outputs(rows, summary_rows, args.summary_dir)


if __name__ == "__main__":
    main()
