import argparse
import json
from pathlib import Path


PYTHON_BIN = "/home/charles/miniconda3/bin/python"
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = REPO_ROOT / "configs" / "study_manifest.json"
TRAIN_SCRIPT = REPO_ROOT / "train.py"


def load_manifest(path, phase=None):
    payload = json.loads(Path(path).read_text())
    runs = payload["runs"]
    if phase is None or phase == "all":
        return runs
    return [run for run in runs if run["phase"] == phase]


def render_command(run):
    parts = [
        f"{PYTHON_BIN} {TRAIN_SCRIPT}",
        f"--output_name {run['run_name']}",
        f"--encoder_type {run['encoder_type']}",
        f"--decoder_size_tag {run['decoder_size_tag']}",
        f"--embed_dim {run['embed_dim']}",
        f"--num_layers {run['num_layers']}",
        f"--num_heads {run['num_heads']}",
        f"--epochs {run['epochs']}",
        f"--batch_size {run['batch_size']}",
        f"--seed {run['seed']}",
        f"--lr_decoder {run['lr_decoder']}",
        f"--lr_backbone {run['lr_backbone']}",
        f"--image_cache_dir {run['image_cache_dir']}",
    ]
    if run["encoder_type"] == "vit":
        parts.extend(
            [
                f"--vit_tune_strategy {run['vit_tune_strategy']}",
                f"--vit_unfreeze_last_n {run['vit_unfreeze_last_n']}",
            ]
        )
    return " ".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--phase", default="all")
    args = parser.parse_args()

    phase = None if args.phase == "all" else args.phase
    for run in load_manifest(args.manifest, phase=phase):
        print(render_command(run))


if __name__ == "__main__":
    main()
