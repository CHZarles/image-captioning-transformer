# Image Captioning: VGG Features or ViT Patch Tokens + Transformer Decoder

## Project Overview

This project implements an image captioning model using:
- **Encoder**: Pre-extracted VGG-16 fc7 features or ViT patch tokens from Flickr8k images
- **Decoder**: Transformer decoder with configurable embedding dimension and layers
- **Task**: Generate natural language captions for images

## Dataset

- **Karpathy Flickr8k** (pre-downloaded at `/tmp/flickr8k/flickr8k/`)
  - 6,000 training / 1,000 validation / 1,000 test images
  - 5 captions per image, vocabulary size ~7,377 words
  - Pre-extracted VGG-16 features (4096-dim) in `vgg_feats.mat`

## Quick Start

### Run a single experiment
```bash
# Small model (fast, ~3 min/epoch on RTX 4060)
python train.py --output_name small --epochs 15 --batch_size 64 --embed_dim 128 --num_layers 2 --num_heads 4 --lr 1e-3

# ViT small (recommended: point --image_cache_dir to a full local Flickr8k image folder)
python train.py \
  --encoder_type vit \
  --freeze_vit \
  --image_cache_dir data/Flicker8k_Dataset \
  --output_name vit_small \
  --epochs 15 \
  --batch_size 16 \
  --embed_dim 128 \
  --num_layers 2 \
  --num_heads 4 \
  --lr 1e-3

# Large model (slower, ~6 min/epoch)
python train.py --output_name large --epochs 15 --batch_size 64 --embed_dim 256 --num_layers 4 --num_heads 8 --lr 1e-3
```

### Run all comparisons (3 models, ~1-2 hours total)
```bash
python compare.py
```

### Evaluate existing checkpoint
```bash
python train.py --eval_only --checkpoint outputs/small/best_model.pt --output_name small

# ViT checkpoints can be evaluated the same way; encoder metadata is restored
python train.py --eval_only --checkpoint outputs/vit_small/best_model.pt --output_name vit_small_eval
```

## Hardware Requirements

| GPU | Epoch time | Total (15 epochs) |
|-----|-----------|-------------------|
| RTX 4060 8GB | ~3-6 min | ~45-90 min |
| RTX 3060 12GB | ~2-4 min | ~30-60 min |

CPU training is also possible (slower).

## Project Structure

```
image_captioning/
├── train.py          # Main training & evaluation script
├── compare.py        # Runs multiple model configs + comparison charts
├── README.md
├── outputs/
│   ├── small/        # Small model results (embed=128, 2 layers)
│   ├── large/        # Large model results (embed=256, 4 layers)
│   ├── medium/       # Medium model results (embed=192, 3 layers)
│   ├── comparison_chart.png
│   └── sensitivity_chart.png
└── data/             # Dataset cache
```

## Output Files

Each experiment produces:
- `config.json` — Hyperparameters
- `best_model.pt` — Best checkpoint (by validation BLEU)
- `training_curve.png` — Loss and validation BLEU curves
- `sample_captions.png` — Predicted vs reference captions
- `sample_captions.txt` — Text version of sample captions
- `test_results.json` — Final BLEU-1/2/3/4 scores

## Expected Results

After 15 epochs on RTX 4060:
- BLEU-1: ~50-65%
- BLEU-2: ~25-40%
- BLEU-3: ~10-20%
- BLEU-4: ~5-12%

## Report Outline

1. **Introduction** — Image captioning task, motivation
2. **Related Works** — CNN feature extraction, attention mechanisms, prior captioning work
3. **Methodology**
   - VGG-16 feature extraction (frozen encoder)
   - Transformer decoder architecture
   - Training: cross-entropy loss, teacher forcing
   - Greedy decoding for inference
4. **Experiments**
   - Dataset: Karpathy Flickr8k split
   - Metrics: BLEU-1/2/3/4
   - Training curves for each model configuration
   - BLEU comparison bar chart
   - Hyperparameter sensitivity analysis
   - Sample generated captions
5. **Analysis** — Model capacity vs performance, computational complexity
6. **Conclusion** — Findings, limitations (no raw images), future work

## AutoDL 快速上手 (32GB 服务器)

```bash
# 1. 租用实例（推荐：PyTorch 2.0 + CUDA 12.1 镜像）
# 镜像选择: "PyTorch 2.0 / 2.1 / 2.2" 均可

# 2. 连接到实例后，克隆代码
git clone https://github.com/CHZarles/image-captioning-transformer.git
cd image-captioning-transformer

# 3. 下载数据集（自动从 Karpathy 源下载）
# 约 50MB，数据集 + VGG 特征已包含
wget -q https://cs.stanford.edu/people/karpathy/deepimagesent/flickr8k.zip
unzip -q flickr8k.zip -d /tmp/
mv /tmp/flickr8k data/

# 4. 运行（32GB 可以跑大模型，batch_size 也可以加大）
python train.py \
  --output_name large --epochs 15 \
  --batch_size 128 --embed_dim 384 \
  --num_layers 6 --num_heads 12 --lr 1e-3

# 5. 预期时间
# Large (embed=384, 6层, bs=128): ~10-15 min/epoch → 约 2.5 小时
```

## Notes

- `--encoder_type vgg` uses `vgg_feats.mat` and keeps the original fast baseline path.
- `--encoder_type vit` works best when `--image_cache_dir` points at a full local Flickr8k JPG directory such as `data/Flicker8k_Dataset/`.
- If only a cache directory is available, the code will reuse cached JPGs and attempt Flickr downloads for misses.
- `--freeze_vit` keeps the pretrained ViT backbone frozen and only trains the patch projection plus decoder.
- ViT runs are slower and use more GPU memory than the VGG baseline because they operate on raw pixels.

## Formal Caption Ablation Study

Formal study runs use the naming pattern:

```text
study_<encoder>_<ft>_<decoder>_s<seed>
```

`<ft>` means the fine-tuning setting, using one of `na`, `frozen`, `partial`, or `full`.

Examples:

- `study_vgg_na_small_s1`
- `study_vit_frozen_small_s1`
- `study_vit_partial_large_s2`

The command examples below are planned study workflow commands. They become available once the corresponding implementation tasks land. The paths shown match the current workstation; other environments can substitute their local Python executable.

### Render planned study commands

```bash
/home/charles/miniconda3/bin/python render_study_commands.py --phase phase1
/home/charles/miniconda3/bin/python render_study_commands.py --phase phase2
/home/charles/miniconda3/bin/python render_study_commands.py --phase phase3_min_extension
```

### Summarize finished study runs

```bash
/home/charles/miniconda3/bin/python summarize_study.py
```

### Compare any two completed runs in the notebook

Edit the `RUN_A` and `RUN_B` dictionaries near the top of `inference_demo.ipynb`.
Each dictionary should provide:

- `label`
- `checkpoint`
- `config`
- `results`

This lets one notebook compare pilot runs and formal `study_*` runs using the same workflow.

### Pilot baselines

See `docs/phase0_baselines.md` for the frozen phase-0 baseline outputs.

### Current study notes

- `docs/phase1_screening_summary.md` records the Phase 1 screening and the selection of `full` and `partial`
- `docs/phase2_decoder_capacity_summary.md` records the completed Phase 2 decoder-capacity runs and their conclusions
