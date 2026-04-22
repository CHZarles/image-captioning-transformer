# Caption Ablation Study Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement formal ablation-study support for encoder choice, ViT tuning strategy, decoder size, study manifests, run metadata, and summary tooling while preserving the current pilot baselines.

**Architecture:** Keep `train.py` as the single training and evaluation entrypoint, but add a few focused helpers around it: CLI plumbing for fine-tuning strategies, runtime metadata capture, a manifest-driven command renderer for server runs, and a result summarizer that turns `study_*` outputs into CSVs and figures. Reuse the current `tests/` package and `unittest` style so the study features are added with TDD rather than one large refactor.

**Tech Stack:** Python 3.13, PyTorch, torchvision, HuggingFace `transformers`, matplotlib, JSON/CSV, Jupyter, unittest.

---

## File Map

- Modify: `train.py`
  - Add formal study CLI flags, ViT tuning strategies, parameter groups, seeds, runtime metadata, and study-friendly config/result fields.
- Modify: `tests/test_vit_pipeline.py`
  - Extend existing ViT pipeline tests for CLI parsing, tuning strategy behavior, and checkpoint arg restoration.
- Create: `tests/test_study_runtime.py`
  - Cover optimizer group creation, metadata assembly, and parameter counting.
- Create: `tests/test_study_manifest.py`
  - Cover manifest loading and command rendering for VGG and ViT study runs.
- Create: `tests/test_summarize_study.py`
  - Cover study result collection, CSV writing, grouped summaries, and plot output.
- Create: `configs/study_manifest.json`
  - Check in the formal Phase 1 and Phase 2 run matrix.
- Create: `render_study_commands.py`
  - Read the manifest and print ready-to-run shell commands for local or remote training.
- Create: `summarize_study.py`
  - Aggregate `study_*` runs into CSV tables and figures for the report.
- Create: `docs/phase0_baselines.md`
  - Freeze and document the current pilot runs and their metrics.
- Modify: `README.md`
  - Document the formal study workflow, manifest rendering, metadata, and summary commands.
- Modify: `inference_demo.ipynb`
  - Replace hard-coded pilot-only defaults with top-cell run selectors so the notebook can compare any two completed study runs.

## Task 1: Freeze Pilot Baselines and Document the Formal Study Workflow

**Files:**
- Create: `docs/phase0_baselines.md`
- Modify: `README.md`

- [ ] **Step 1: Write the baseline-preservation document**

```markdown
# Phase 0 Pilot Baselines

These runs are frozen pilot baselines and must not be overwritten by formal study runs:

- `outputs/baseline_vgg_small`
- `outputs/baseline_vgg_small_best_eval`
- `outputs/vit_small`
- `outputs/vit_small_best_eval`

## Pilot Metrics

| Run | Encoder | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 |
| --- | --- | ---: | ---: | ---: | ---: |
| `baseline_vgg_small_best_eval` | `vgg16-fc7-frozen` | 27.64 | 14.45 | 8.73 | 5.99 |
| `vit_small_best_eval` | `google/vit-base-patch16-224-in21k-patch-tokens` | 31.09 | 18.17 | 11.72 | 8.13 |

## Policy

- Formal experiments must use the `study_` prefix.
- Pilot runs remain available for sanity checks and qualitative examples.
- Final multi-seed tables must use only formal study runs.
```

- [ ] **Step 2: Verify the document references real pilot outputs**

Run: `test -d outputs/baseline_vgg_small && test -d outputs/vit_small && test -f outputs/baseline_vgg_small_best_eval/test_results.json && test -f outputs/vit_small_best_eval/test_results.json && echo baseline-doc-inputs-ok`
Expected: prints `baseline-doc-inputs-ok`

- [ ] **Step 3: Add a formal-study section to the README**

```markdown
## Formal Caption Ablation Study

Formal study runs use the naming pattern:

```text
study_<encoder>_<ft>_<decoder>_s<seed>
```

Examples:

- `study_vgg_na_small_s1`
- `study_vit_frozen_small_s1`
- `study_vit_partial_large_s2`

### Render planned study commands

```bash
/home/charles/miniconda3/bin/python render_study_commands.py --phase phase1
/home/charles/miniconda3/bin/python render_study_commands.py --phase phase2
```

### Summarize finished study runs

```bash
/home/charles/miniconda3/bin/python summarize_study.py
```

### Pilot baselines

See `docs/phase0_baselines.md` for the frozen phase-0 baseline outputs.
```

- [ ] **Step 4: Review the docs diff**

Run: `git diff -- docs/phase0_baselines.md README.md`
Expected: diff shows only the new phase-0 baseline note and the formal-study workflow section

- [ ] **Step 5: Commit**

```bash
git add docs/phase0_baselines.md README.md
git commit -m "docs: freeze pilot baselines and study workflow"
```

## Task 2: Add ViT Tuning Strategy CLI and Backbone Freezing Logic

**Files:**
- Modify: `train.py`
- Modify: `tests/test_vit_pipeline.py`

- [ ] **Step 1: Write the failing tests**

```python
class DummyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))


class DummyViTBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = types.SimpleNamespace(
            layer=torch.nn.ModuleList([DummyBlock() for _ in range(6)])
        )
        self.layernorm = torch.nn.LayerNorm(1)


class VitConfigTest(unittest.TestCase):
    def test_parse_args_accepts_vit_tune_strategy_flags(self):
        args = parse_args([
            "--encoder_type", "vit",
            "--vit_tune_strategy", "partial",
            "--vit_unfreeze_last_n", "3",
        ])

        self.assertEqual(args.encoder_type, "vit")
        self.assertEqual(args.vit_tune_strategy, "partial")
        self.assertEqual(args.vit_unfreeze_last_n, 3)

    def test_apply_vit_tuning_strategy_partial_unfreezes_last_blocks(self):
        vit = DummyViTBackbone()

        apply_vit_tuning_strategy(vit, strategy="partial", unfreeze_last_n=2)

        frozen_flags = [any(p.requires_grad for p in block.parameters()) for block in vit.encoder.layer]
        self.assertEqual(frozen_flags, [False, False, False, False, True, True])
        self.assertTrue(any(p.requires_grad for p in vit.layernorm.parameters()))

    def test_restore_args_from_checkpoint_uses_vit_tune_strategy(self):
        args = Namespace(
            encoder_type="vgg",
            freeze_vit=False,
            vit_model_name="google/vit-base-patch16-224-in21k",
            vit_tune_strategy="frozen",
            vit_unfreeze_last_n=3,
            embed_dim=256,
            num_layers=4,
            num_heads=8,
            max_len=64,
        )
        checkpoint = {
            "vocab_size": 10,
            "word2idx": {"<pad>": 0},
            "idx2word": {0: "<pad>"},
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "encoder_type": "vit",
            "vit_tune_strategy": "partial",
            "vit_unfreeze_last_n": 2,
            "vit_model_name": "google/vit-base-patch16-224-in21k",
        }

        restore_args_from_checkpoint(args, checkpoint)

        self.assertEqual(args.encoder_type, "vit")
        self.assertEqual(args.vit_tune_strategy, "partial")
        self.assertEqual(args.vit_unfreeze_last_n, 2)
```

- [ ] **Step 2: Run the targeted tests to confirm they fail first**

Run: `/home/charles/miniconda3/bin/python -m unittest tests.test_vit_pipeline.VitConfigTest.test_parse_args_accepts_vit_tune_strategy_flags tests.test_vit_pipeline.VitConfigTest.test_apply_vit_tuning_strategy_partial_unfreezes_last_blocks tests.test_vit_pipeline.VitConfigTest.test_restore_args_from_checkpoint_uses_vit_tune_strategy -v`
Expected: FAIL because `parse_args` does not know `--vit_tune_strategy` and `apply_vit_tuning_strategy` does not exist yet

- [ ] **Step 3: Implement the minimal tuning-strategy support in `train.py`**

```python
def apply_vit_tuning_strategy(vit_backbone, strategy="frozen", unfreeze_last_n=3):
    for param in vit_backbone.parameters():
        param.requires_grad = False

    if strategy == "frozen":
        return

    if strategy == "full":
        for param in vit_backbone.parameters():
            param.requires_grad = True
        return

    if strategy != "partial":
        raise ValueError(f"Unsupported vit_tune_strategy: {strategy}")

    blocks = list(getattr(vit_backbone.encoder, "layer", []))
    if unfreeze_last_n > 0:
        for block in blocks[-unfreeze_last_n:]:
            for param in block.parameters():
                param.requires_grad = True

    for attr_name in ("layernorm", "post_layernorm"):
        module = getattr(vit_backbone, attr_name, None)
        if module is not None:
            for param in module.parameters():
                param.requires_grad = True


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--max_len", type=int, default=64)
    parser.add_argument("--output_name", type=str, default=None)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--encoder_type", choices=["vgg", "vit"], default="vgg")
    parser.add_argument("--freeze_vit", action="store_true")
    parser.add_argument("--vit_tune_strategy", choices=["frozen", "partial", "full"], default=None)
    parser.add_argument("--vit_unfreeze_last_n", type=int, default=3)
    parser.add_argument("--vit_model_name", type=str, default="google/vit-base-patch16-224-in21k")
    parser.add_argument("--image_cache_dir", type=str, default=IMAGE_CACHE_DIR)
    return parser.parse_args(argv)


def resolve_vit_tune_strategy(args):
    if args.vit_tune_strategy is not None:
        return args.vit_tune_strategy
    if getattr(args, "freeze_vit", False):
        return "frozen"
    return "full" if args.encoder_type == "vit" else "na"
```

```python
class CaptionTransformer(torch.nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=256,
        nhead=8,
        num_layers=4,
        dim_feedforward=1024,
        dropout=0.1,
        feat_dim=4096,
        encoder_type="vgg",
        vit_model_name="google/vit-base-patch16-224-in21k",
        freeze_vit=False,
        vit_tune_strategy="frozen",
        vit_unfreeze_last_n=3,
    ):
        super().__init__()
        self.encoder_type = encoder_type
        self.embed_dim = embed_dim
        self.vit_tune_strategy = vit_tune_strategy
        self.vit_unfreeze_last_n = vit_unfreeze_last_n
        if encoder_type == "vgg":
            self.feature_encoder = FeatureEncoder(feat_dim, embed_dim)
            self.vit_backbone = None
            self.visual_projection = None
        elif encoder_type == "vit":
            self.feature_encoder = None
            self.vit_backbone = ViTModel.from_pretrained(vit_model_name)
            strategy = vit_tune_strategy
            if freeze_vit and vit_tune_strategy == "full":
                strategy = "frozen"
            apply_vit_tuning_strategy(self.vit_backbone, strategy, vit_unfreeze_last_n)
            self.visual_projection = torch.nn.Linear(self.vit_backbone.config.hidden_size, embed_dim)
        else:
            raise ValueError(f"Unsupported encoder_type: {encoder_type}")
```

```python
def restore_args_from_checkpoint(args, ckpt, checkpoint_path=None):
    config_defaults = {}
    if checkpoint_path:
        config_path = os.path.join(os.path.dirname(checkpoint_path), "config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                config_defaults = json.load(f)

    for key in (
        "encoder_type",
        "freeze_vit",
        "vit_model_name",
        "vit_tune_strategy",
        "vit_unfreeze_last_n",
        "embed_dim",
        "num_layers",
        "num_heads",
        "max_len",
    ):
        if key in ckpt:
            setattr(args, key, ckpt[key])
        elif key in config_defaults:
            setattr(args, key, config_defaults[key])
    return args
```

- [ ] **Step 4: Run the targeted tests again**

Run: `/home/charles/miniconda3/bin/python -m unittest tests.test_vit_pipeline.VitConfigTest.test_parse_args_accepts_vit_tune_strategy_flags tests.test_vit_pipeline.VitConfigTest.test_apply_vit_tuning_strategy_partial_unfreezes_last_blocks tests.test_vit_pipeline.VitConfigTest.test_restore_args_from_checkpoint_uses_vit_tune_strategy -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add train.py tests/test_vit_pipeline.py
git commit -m "feat: add vit tuning strategies for study runs"
```

## Task 3: Add Seeds, Optimizer Parameter Groups, and Runtime Metadata

**Files:**
- Modify: `train.py`
- Create: `tests/test_study_runtime.py`

- [ ] **Step 1: Write the failing tests**

```python
import types
import unittest
from argparse import Namespace

import torch

from train import build_optimizer, build_run_metadata, count_parameters


class DummyBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))


class DummyStudyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vit_backbone = DummyBackbone()
        self.visual_projection = torch.nn.Linear(2, 2)
        self.decoder = torch.nn.Linear(2, 2)
        self.token_embedding = torch.nn.Embedding(4, 2)


class StudyRuntimeTest(unittest.TestCase):
    def test_build_optimizer_splits_backbone_and_decoder_groups(self):
        model = DummyStudyModel()
        args = Namespace(
            lr=1e-3,
            lr_decoder=1e-3,
            lr_backbone=1e-5,
            encoder_type="vit",
        )

        optimizer = build_optimizer(model, args)

        self.assertEqual(len(optimizer.param_groups), 2)
        self.assertEqual(optimizer.param_groups[0]["lr"], 1e-3)
        self.assertEqual(optimizer.param_groups[1]["lr"], 1e-5)

    def test_count_parameters_returns_total_and_trainable(self):
        model = DummyStudyModel()
        for param in model.vit_backbone.parameters():
            param.requires_grad = False

        total_params, trainable_params = count_parameters(model)

        self.assertGreater(total_params, trainable_params)
        self.assertGreater(trainable_params, 0)

    def test_build_run_metadata_includes_study_fields(self):
        args = Namespace(
            output_name="study_vit_partial_small_s1",
            encoder_type="vit",
            vit_tune_strategy="partial",
            vit_unfreeze_last_n=3,
            decoder_size_tag="small",
            seed=1,
            lr_decoder=1e-3,
            lr_backbone=1e-5,
        )

        metadata = build_run_metadata(
            args=args,
            total_params=123,
            trainable_params=45,
            epoch_times=[12.0, 10.0],
            total_train_time=25.5,
            peak_gpu_memory_mb=2048.0,
        )

        self.assertEqual(metadata["run_name"], "study_vit_partial_small_s1")
        self.assertEqual(metadata["encoder_type"], "vit")
        self.assertEqual(metadata["vit_tune_strategy"], "partial")
        self.assertEqual(metadata["decoder_size_tag"], "small")
        self.assertEqual(metadata["seed"], 1)
        self.assertEqual(metadata["mean_epoch_time_sec"], 11.0)
        self.assertEqual(metadata["peak_gpu_memory_mb"], 2048.0)
```

- [ ] **Step 2: Run the new tests to confirm they fail**

Run: `/home/charles/miniconda3/bin/python -m unittest tests.test_study_runtime -v`
Expected: FAIL with `ImportError` because `build_optimizer`, `build_run_metadata`, and `count_parameters` do not exist yet

- [ ] **Step 3: Implement the runtime helpers and wire them into training**

```python
def set_random_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def build_optimizer(model, args):
    decoder_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("vit_backbone."):
            backbone_params.append(param)
        else:
            decoder_params.append(param)

    groups = []
    if decoder_params:
        groups.append({"params": decoder_params, "lr": args.lr_decoder})
    if backbone_params:
        groups.append({"params": backbone_params, "lr": args.lr_backbone})
    return torch.optim.AdamW(groups, weight_decay=0.01)


def build_run_metadata(args, total_params, trainable_params, epoch_times, total_train_time, peak_gpu_memory_mb):
    return {
        "run_name": args.output_name,
        "encoder_type": args.encoder_type,
        "vit_tune_strategy": getattr(args, "vit_tune_strategy", "na"),
        "vit_unfreeze_last_n": getattr(args, "vit_unfreeze_last_n", 0),
        "decoder_size_tag": getattr(args, "decoder_size_tag", "custom"),
        "seed": args.seed,
        "lr_decoder": args.lr_decoder,
        "lr_backbone": args.lr_backbone,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "epoch_times_sec": epoch_times,
        "mean_epoch_time_sec": sum(epoch_times) / len(epoch_times) if epoch_times else 0.0,
        "total_train_time_sec": total_train_time,
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
    }
```

```python
def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr_decoder", type=float, default=1e-3)
    parser.add_argument("--lr_backbone", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--decoder_size_tag", choices=["small", "large", "custom"], default="custom")
    # keep the existing arguments here as well
    return parser.parse_args(argv)
```

```python
def train(args):
    set_random_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.lr_decoder is None:
        args.lr_decoder = args.lr
    if args.lr_backbone is None:
        args.lr_backbone = args.lr

    # existing dataset and model creation stay in place
    total_params, trainable_params = count_parameters(model)
    optimizer = build_optimizer(model, args)
    epoch_times = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    # inside the epoch loop
    epoch_time = time.time() - epoch_start
    epoch_times.append(epoch_time)

    # after training and test evaluation
    peak_gpu_memory_mb = 0.0
    if torch.cuda.is_available():
        peak_gpu_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    metadata = build_run_metadata(
        args=args,
        total_params=total_params,
        trainable_params=trainable_params,
        epoch_times=epoch_times,
        total_train_time=total_time,
        peak_gpu_memory_mb=peak_gpu_memory_mb,
    )
    with open(os.path.join(run_dir, "run_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
```

```python
results = {
    "run_name": run_name,
    "encoder": "vgg16-fc7-frozen" if args.encoder_type == "vgg" else f"{args.vit_model_name}-patch-tokens",
    "encoder_type": args.encoder_type,
    "vit_tune_strategy": getattr(args, "vit_tune_strategy", "na"),
    "decoder_size_tag": getattr(args, "decoder_size_tag", "custom"),
    "seed": args.seed,
    "bleu1": bleu_scores["precisions"][0] * 100,
    "bleu2": bleu_scores["precisions"][1] * 100,
    "bleu3": bleu_scores["precisions"][2] * 100,
    "bleu4": bleu_scores["bleu"] * 100,
}
```

- [ ] **Step 4: Run the new runtime tests and the existing full suite**

Run: `/home/charles/miniconda3/bin/python -m unittest tests.test_study_runtime -v && /home/charles/miniconda3/bin/python -m unittest discover -s tests -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add train.py tests/test_study_runtime.py
git commit -m "feat: add study runtime metadata and optimizer groups"
```

## Task 4: Add a Study Manifest and Command Renderer for Server Execution

**Files:**
- Create: `configs/study_manifest.json`
- Create: `render_study_commands.py`
- Create: `tests/test_study_manifest.py`

- [ ] **Step 1: Write the failing tests**

```python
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

        self.assertIn("--encoder_type vit", command)
        self.assertIn("--vit_tune_strategy partial", command)
        self.assertIn("--vit_unfreeze_last_n 3", command)
        self.assertIn("--decoder_size_tag small", command)
        self.assertIn("--lr_backbone 1e-05", command)
        self.assertIn("--output_name study_vit_partial_small_s1", command)
```

- [ ] **Step 2: Run the manifest tests to confirm they fail**

Run: `/home/charles/miniconda3/bin/python -m unittest tests.test_study_manifest -v`
Expected: FAIL because `render_study_commands.py` does not exist yet

- [ ] **Step 3: Implement the manifest file and renderer**

```json
{
  "runs": [
    {
      "phase": "phase1",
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
      "lr_decoder": 0.001,
      "lr_backbone": 0.001,
      "image_cache_dir": "data/Flicker8k_Dataset"
    },
    {
      "phase": "phase1",
      "run_name": "study_vit_frozen_small_s1",
      "encoder_type": "vit",
      "vit_tune_strategy": "frozen",
      "vit_unfreeze_last_n": 3,
      "decoder_size_tag": "small",
      "embed_dim": 128,
      "num_layers": 2,
      "num_heads": 4,
      "epochs": 15,
      "batch_size": 16,
      "seed": 1,
      "lr_decoder": 0.001,
      "lr_backbone": 0.00001,
      "image_cache_dir": "data/Flicker8k_Dataset"
    }
  ]
}
```

```python
import argparse
import json
from pathlib import Path


def load_manifest(path, phase=None):
    payload = json.loads(Path(path).read_text())
    runs = payload["runs"]
    if phase is None or phase == "all":
        return runs
    return [run for run in runs if run["phase"] == phase]


def render_command(run):
    parts = [
        "/home/charles/miniconda3/bin/python train.py",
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
        parts.extend([
            f"--vit_tune_strategy {run['vit_tune_strategy']}",
            f"--vit_unfreeze_last_n {run['vit_unfreeze_last_n']}",
        ])
    return " ".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="configs/study_manifest.json")
    parser.add_argument("--phase", default="all")
    args = parser.parse_args()

    for run in load_manifest(args.manifest, phase=args.phase):
        print(render_command(run))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the manifest tests and render Phase 1 commands**

Run: `/home/charles/miniconda3/bin/python -m unittest tests.test_study_manifest -v && /home/charles/miniconda3/bin/python render_study_commands.py --phase phase1 | sed -n '1,8p'`
Expected: tests PASS, then printed `train.py` commands for the Phase 1 runs

- [ ] **Step 5: Commit**

```bash
git add configs/study_manifest.json render_study_commands.py tests/test_study_manifest.py
git commit -m "feat: add study manifest and command renderer"
```

## Task 5: Add Study Result Aggregation and Plot Generation

**Files:**
- Create: `summarize_study.py`
- Create: `tests/test_summarize_study.py`

- [ ] **Step 1: Write the failing tests**

```python
import csv
import json
import tempfile
import unittest
from pathlib import Path

from summarize_study import collect_rows, summarize_rows, write_outputs


class SummarizeStudyTest(unittest.TestCase):
    def test_collect_rows_reads_formal_study_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            run_dir = root / "study_vit_partial_small_s1"
            run_dir.mkdir()
            (run_dir / "config.json").write_text(json.dumps({"output_name": "study_vit_partial_small_s1"}))
            (run_dir / "run_metadata.json").write_text(json.dumps({
                "run_name": "study_vit_partial_small_s1",
                "encoder_type": "vit",
                "vit_tune_strategy": "partial",
                "decoder_size_tag": "small",
                "seed": 1,
                "mean_epoch_time_sec": 12.5,
                "peak_gpu_memory_mb": 2048.0,
                "total_params": 100,
                "trainable_params": 20,
            }))
            (run_dir / "test_results.json").write_text(json.dumps({
                "bleu1": 30.0,
                "bleu2": 18.0,
                "bleu3": 12.0,
                "bleu4": 8.0,
            }))

            rows = collect_rows(root)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["run_name"], "study_vit_partial_small_s1")
        self.assertEqual(rows[0]["bleu4"], 8.0)

    def test_summarize_rows_groups_by_encoder_strategy_and_decoder(self):
        rows = [
            {"run_name": "study_vit_partial_small_s1", "encoder_type": "vit", "vit_tune_strategy": "partial", "decoder_size_tag": "small", "seed": 1, "bleu4": 8.0, "mean_epoch_time_sec": 12.0, "peak_gpu_memory_mb": 2048.0},
            {"run_name": "study_vit_partial_small_s2", "encoder_type": "vit", "vit_tune_strategy": "partial", "decoder_size_tag": "small", "seed": 2, "bleu4": 9.0, "mean_epoch_time_sec": 14.0, "peak_gpu_memory_mb": 2050.0},
        ]

        summary = summarize_rows(rows)

        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["mean_bleu4"], 8.5)
        self.assertEqual(summary[0]["num_seeds"], 2)

    def test_write_outputs_creates_csv_and_figures(self):
        rows = [{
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
        }]
        summary = [{
            "encoder_type": "vgg",
            "vit_tune_strategy": "na",
            "decoder_size_tag": "small",
            "num_seeds": 1,
            "mean_bleu4": 6.0,
            "std_bleu4": 0.0,
            "mean_epoch_time_sec": 10.0,
            "mean_peak_gpu_memory_mb": 1024.0,
        }]

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            write_outputs(rows, summary, out_dir)
            self.assertTrue((out_dir / "study_runs.csv").exists())
            self.assertTrue((out_dir / "study_summary.csv").exists())
            self.assertTrue((out_dir / "bleu4_vs_epoch_time.png").exists())
            self.assertTrue((out_dir / "bleu4_vs_peak_memory.png").exists())
```

- [ ] **Step 2: Run the summary tests to verify they fail**

Run: `/home/charles/miniconda3/bin/python -m unittest tests.test_summarize_study -v`
Expected: FAIL because `summarize_study.py` does not exist yet

- [ ] **Step 3: Implement the summarization tool**

```python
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
        metadata_path = run_dir / "run_metadata.json"
        results_path = run_dir / "test_results.json"
        if not metadata_path.exists() or not results_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text())
        results = json.loads(results_path.read_text())
        row = {**metadata, **results}
        rows.append(row)
    return rows


def summarize_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        key = (row["encoder_type"], row["vit_tune_strategy"], row["decoder_size_tag"])
        grouped[key].append(row)

    summary_rows = []
    for (encoder_type, vit_tune_strategy, decoder_size_tag), items in grouped.items():
        bleu4_values = [item["bleu4"] for item in items]
        epoch_times = [item["mean_epoch_time_sec"] for item in items]
        memories = [item["peak_gpu_memory_mb"] for item in items]
        mean_bleu4 = sum(bleu4_values) / len(bleu4_values)
        mean_epoch_time = sum(epoch_times) / len(epoch_times)
        mean_memory = sum(memories) / len(memories)
        std_bleu4 = 0.0
        if len(bleu4_values) > 1:
            variance = sum((value - mean_bleu4) ** 2 for value in bleu4_values) / len(bleu4_values)
            std_bleu4 = variance ** 0.5
        summary_rows.append({
            "encoder_type": encoder_type,
            "vit_tune_strategy": vit_tune_strategy,
            "decoder_size_tag": decoder_size_tag,
            "num_seeds": len(items),
            "mean_bleu4": mean_bleu4,
            "std_bleu4": std_bleu4,
            "mean_epoch_time_sec": mean_epoch_time,
            "mean_peak_gpu_memory_mb": mean_memory,
        })
    return sorted(summary_rows, key=lambda row: row["mean_bleu4"], reverse=True)


def write_outputs(rows, summary_rows, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "study_runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with (output_dir / "study_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    x = [row["mean_epoch_time_sec"] for row in summary_rows]
    y = [row["mean_bleu4"] for row in summary_rows]
    plt.figure(figsize=(7, 5))
    plt.scatter(x, y)
    for row in summary_rows:
        label = f"{row['encoder_type']}-{row['vit_tune_strategy']}-{row['decoder_size_tag']}"
        plt.annotate(label, (row["mean_epoch_time_sec"], row["mean_bleu4"]))
    plt.xlabel("Mean Epoch Time (sec)")
    plt.ylabel("Mean BLEU-4")
    plt.tight_layout()
    plt.savefig(output_dir / "bleu4_vs_epoch_time.png", dpi=150)
    plt.close()

    x = [row["mean_peak_gpu_memory_mb"] for row in summary_rows]
    y = [row["mean_bleu4"] for row in summary_rows]
    plt.figure(figsize=(7, 5))
    plt.scatter(x, y)
    for row in summary_rows:
        label = f"{row['encoder_type']}-{row['vit_tune_strategy']}-{row['decoder_size_tag']}"
        plt.annotate(label, (row["mean_peak_gpu_memory_mb"], row["mean_bleu4"]))
    plt.xlabel("Mean Peak GPU Memory (MB)")
    plt.ylabel("Mean BLEU-4")
    plt.tight_layout()
    plt.savefig(output_dir / "bleu4_vs_peak_memory.png", dpi=150)
    plt.close()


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
```

- [ ] **Step 4: Run the summary tests and exercise the script against real outputs**

Run: `/home/charles/miniconda3/bin/python -m unittest tests.test_summarize_study -v && /home/charles/miniconda3/bin/python summarize_study.py --outputs_dir outputs --summary_dir outputs/study_summary`
Expected: tests PASS; the script either writes `outputs/study_summary/*` if formal study runs exist, or exits with `No study_* runs...` until formal runs are created

- [ ] **Step 5: Commit**

```bash
git add summarize_study.py tests/test_summarize_study.py
git commit -m "feat: add study result summarization"
```

## Task 6: Make the Notebook Compare Arbitrary Formal Study Runs

**Files:**
- Modify: `inference_demo.ipynb`
- Modify: `README.md`

- [ ] **Step 1: Replace hard-coded run paths with top-cell selectors**

```python
RUN_A = {
    "label": "VGG Pilot",
    "checkpoint": PROJECT_ROOT / "outputs" / "baseline_vgg_small" / "best_model.pt",
    "config": PROJECT_ROOT / "outputs" / "baseline_vgg_small" / "config.json",
    "results": PROJECT_ROOT / "outputs" / "baseline_vgg_small_best_eval" / "test_results.json",
}

RUN_B = {
    "label": "ViT Pilot",
    "checkpoint": PROJECT_ROOT / "outputs" / "vit_small" / "best_model.pt",
    "config": PROJECT_ROOT / "outputs" / "vit_small" / "config.json",
    "results": PROJECT_ROOT / "outputs" / "vit_small_best_eval" / "test_results.json",
}
```

```python
bundle_a = load_run_bundle(
    name=RUN_A["label"],
    checkpoint_path=RUN_A["checkpoint"],
    config_path=RUN_A["config"],
    results_path=RUN_A["results"],
)

bundle_b = load_run_bundle(
    name=RUN_B["label"],
    checkpoint_path=RUN_B["checkpoint"],
    config_path=RUN_B["config"],
    results_path=RUN_B["results"],
)
```

```python
metrics = ["bleu1", "bleu2", "bleu3", "bleu4"]
a_scores = [bundle_a.results[m] for m in metrics]
b_scores = [bundle_b.results[m] for m in metrics]
```

- [ ] **Step 2: Update helper functions to use `bundle_a` and `bundle_b` rather than fixed VGG and ViT names**

```python
def compare_one(index: int):
    first = predict_caption(bundle_a, index)
    second = predict_caption(bundle_b, index)
    reference = first["reference"]
    first_bleu = sentence_bleu4(first["prediction"], reference)
    second_bleu = sentence_bleu4(second["prediction"], reference)

    winner = bundle_b.name if second_bleu > first_bleu else bundle_a.name if first_bleu > second_bleu else "Tie"
    # keep the existing plotting structure, but replace the fixed VGG/ViT labels with bundle_a.name and bundle_b.name
```

- [ ] **Step 3: Document the run-selector workflow in the README**

```markdown
### Compare any two completed runs in the notebook

Edit the `RUN_A` and `RUN_B` dictionaries at the top of `inference_demo.ipynb`.
Each dictionary needs:

- `label`
- `checkpoint`
- `config`
- `results`

This supports pilot runs and formal `study_*` runs with the same notebook.
```

- [ ] **Step 4: Execute the notebook to verify it still runs end-to-end**

Run: `/home/charles/miniconda3/bin/jupyter nbconvert --to notebook --execute /home/charles/final_hw/image_captioning/inference_demo.ipynb --output /tmp/inference_demo.executed.ipynb`
Expected: exit code `0` and an executed notebook written to `/tmp/inference_demo.executed.ipynb`

- [ ] **Step 5: Commit**

```bash
git add inference_demo.ipynb README.md
git commit -m "feat: make notebook compare arbitrary study runs"
```

## Self-Review Checklist

- Spec coverage:
  - baseline preservation is covered by Task 1
  - ViT frozen/partial/full strategy support is covered by Task 2
  - decoder and runtime metadata needed for cost analysis are covered by Task 3
  - server execution scaffolding is covered by Task 4
  - quantitative aggregation and plots are covered by Task 5
  - qualitative comparison workflow is covered by Task 6
- Placeholder scan:
  - no `TODO`, `TBD`, or deferred implementation markers remain
  - strategy-selection placeholders from the design doc are handled by the checked-in manifest and by the documented ranking rule rather than leaving the implementation unspecified
- Type consistency:
  - CLI and metadata use `vit_tune_strategy`, `vit_unfreeze_last_n`, `decoder_size_tag`, `lr_decoder`, and `lr_backbone` consistently across `train.py`, tests, manifest rows, and summary outputs
