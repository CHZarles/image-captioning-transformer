"""
Compare different Transformer decoder configurations on Karpathy Flickr8k.
Experiments:
  1. Small model:   embed=128, layers=2, heads=4
  2. Large model:  embed=256, layers=4, heads=8
  3. Medium model: embed=192, layers=3, heads=6

This studies the effect of model capacity on captioning quality.
"""

import subprocess
import sys
import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")


def run_experiment(output_name, embed_dim, num_layers, num_heads, epochs, batch_size, lr):
    """Run a single experiment."""
    cmd = [
        sys.executable,
        os.path.join(PROJECT_ROOT, "train.py"),
        "--output_name", output_name,
        "--embed_dim", str(embed_dim),
        "--num_layers", str(num_layers),
        "--num_heads", str(num_heads),
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
        "--lr", str(lr),
    ]
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print(f"{'='*60}")
    result = subprocess.run(cmd)
    return result.returncode == 0


def load_results(output_name):
    """Load test results from a run."""
    path = os.path.join(OUTPUT_DIR, output_name, "test_results.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def plot_comparison(results_dict, save_path):
    """Plot comparison of all model configurations."""
    names = list(results_dict.keys())
    metrics = ["bleu1", "bleu2", "bleu3", "bleu4"]
    metric_labels = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]

    x = np.arange(len(metrics))
    width = 0.8 / len(names)
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    ax1 = axes[0]

    for i, name in enumerate(names):
        vals = [results_dict[name].get(m, 0) for m in metrics]
        offset = (i - len(names)/2 + 0.5) * width
        bars = ax1.bar(x + offset, vals, width * 0.9, label=name, color=colors[i % len(colors)])
        for bar, val in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                     f"{val:.1f}", ha="center", va="bottom", fontsize=7)

    ax1.set_ylabel("BLEU Score (%)")
    ax1.set_title("Model Capacity Comparison: BLEU Scores on Flickr8k")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_labels)
    ax1.legend(fontsize=8)
    max_val = max(max(results_dict[n].get(m, 0) for n in names) for m in metrics)
    ax1.set_ylim(0, max_val * 1.3)
    ax1.grid(axis="y", alpha=0.3)

    # Summary table
    ax2 = axes[1]
    ax2.axis("off")

    table_data = [["Config", "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "Best"]]
    for name in names:
        r = results_dict[name]
        vals = [r.get(m, 0) for m in metrics]
        best_metric = metric_labels[np.argmax(vals)]
        table_data.append([name, f"{vals[0]:.1f}%", f"{vals[1]:.1f}%",
                          f"{vals[2]:.1f}%", f"{vals[3]:.1f}%", best_metric])

    table = ax2.table(cellText=table_data, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 2)

    for j in range(6):
        table[(0, j)].set_facecolor("#4C78A8")
        table[(0, j)].set_text_props(color="white", weight="bold")

    for i, name in enumerate(names):
        vals = [results_dict[name].get(m, 0) for m in metrics]
        best_idx = np.argmax(vals)
        for j in range(6):
            if j == best_idx + 1:
                table[(i+1, j)].set_facecolor("#D4E6F1")

    ax2.set_title("Performance Summary", fontsize=11, pad=20)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Comparison chart saved to {save_path}")


def plot_sensitivity(results_dict, save_path):
    """Plot hyperparameter sensitivity analysis."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Embedding dimension sensitivity
    ax = axes[0]
    labels = []
    bleu4_vals = []
    for name in results_dict:
        bleu4_vals.append(results_dict[name].get("bleu4", 0))
        labels.append(name)
    ax.bar(labels, bleu4_vals, color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_ylabel("BLEU-4 (%)")
    ax.set_title("Model Capacity vs BLEU-4")
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(bleu4_vals):
        ax.text(i, v + 0.1, f"{v:.2f}%", ha="center", fontsize=9)

    # BLEU breakdown for all configs
    ax = axes[1]
    metrics = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]
    bleu_keys = ["bleu1", "bleu2", "bleu3", "bleu4"]
    x = np.arange(len(metrics))
    w = 0.25

    for i, name in enumerate(list(results_dict.keys())):
        vals = [results_dict[name].get(m, 0) for m in bleu_keys]
        ax.bar(x + i*w, vals, w, label=name)

    ax.set_xticks(x + w)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("BLEU Score (%)")
    ax.set_title("BLEU Breakdown by Configuration")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Training efficiency
    ax = axes[2]
    for i, name in enumerate(results_dict):
        r = results_dict[name]
        bleu_vals = [r.get(m, 0) for m in bleu_keys]
        ax.plot(metrics, bleu_vals, "o-", label=name)

    ax.set_ylabel("BLEU Score (%)")
    ax.set_title("BLEU Scores: All Metrics")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Sensitivity chart saved to {save_path}")


def main():
    EPOCHS = 15
    BATCH_SIZE = 64
    LR = 1e-3

    print("=" * 60)
    print("Image Captioning: Model Capacity Comparison")
    print(f"Settings: epochs={EPOCHS}, batch_size={BATCH_SIZE}, lr={LR}")
    print(f"Dataset: Karpathy Flickr8k (VGG features + captions)")
    print("=" * 60)

    experiments = [
        ("small",  128, 2, 4),    # Small:  embed=128, layers=2, heads=4
        ("large",  256, 4, 8),    # Large:  embed=256, layers=4, heads=8
        ("medium", 192, 3, 6),    # Medium: embed=192, layers=3, heads=6
    ]

    results = {}
    for name, embed_dim, num_layers, num_heads in experiments:
        run_experiment(
            output_name=name,
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            lr=LR,
        )
        r = load_results(name)
        if r:
            results[name] = r
            print(f"\n>>> {name}: BLEU-4 = {r['bleu4']:.2f}%")

    if len(results) >= 2:
        display_names = {
            "small":  "Small\nembed=128\n2 layers",
            "medium": "Medium\nembed=192\n3 layers",
            "large":  "Large\nembed=256\n4 layers",
        }
        display_results = {display_names.get(k, k): v for k, v in results.items()}

        plot_comparison(display_results, os.path.join(OUTPUT_DIR, "comparison_chart.png"))
        plot_sensitivity(display_results, os.path.join(OUTPUT_DIR, "sensitivity_chart.png"))
    else:
        print("\nNot enough results for comparison chart.")


if __name__ == "__main__":
    main()
