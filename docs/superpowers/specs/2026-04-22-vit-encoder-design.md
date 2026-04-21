# ViT Encoder Replacement Design

## Summary

This design adds a second image captioning experiment that replaces the current frozen VGG feature input with a pre-trained ViT image encoder while preserving the existing Transformer decoder training loop and evaluation outputs.

The recommended design is:
- keep the current VGG baseline unchanged
- add `--encoder_type {vgg,vit}` to the training entrypoint
- for `vit`, automatically download and cache source images from Flickr into `data/flickr_images/`
- encode images with a pre-trained ViT-B/16
- pass ViT patch-token outputs through a projection layer into the existing decoder cross-attention memory
- run a `vit_small` experiment with the same decoder capacity as `baseline_vgg_small`

This keeps the comparison fair: the decoder, BLEU computation path, logging, and output artifacts remain aligned across VGG and ViT experiments.

## Goals

- Add a ViT-based captioning experiment without removing the current VGG-based path.
- Preserve the current CLI entrypoint and output artifact structure.
- Keep the decoder architecture comparable across experiments.
- Support automatic image download and local caching so the dataset is not tied to `/tmp` and can be reused.
- Make the first ViT experiment reproducible and safe to re-run.

## Non-Goals

- Do not replace the decoder with a HuggingFace text decoder.
- Do not rewrite evaluation metrics in this change.
- Do not support arbitrary user-uploaded images in the first implementation.
- Do not optimize for distributed training or large-scale throughput.

## Current State

The current project trains a captioning decoder from pre-extracted VGG fc7 features stored in `vgg_feats.mat`. The model path is:
- load dataset metadata from `dataset.json`
- load a single 4096-dim feature vector per image
- project features to decoder embedding size
- train a Transformer decoder with teacher forcing
- evaluate with greedy decoding and BLEU

This means the project does not currently train or fine-tune an image encoder. ViT support requires access to image pixels and a second encoder path.

## Proposed Architecture

### Encoder Modes

The training script gains a new argument:
- `--encoder_type vgg` (default)
- `--encoder_type vit`

The two modes behave as follows.

#### VGG mode

This mode preserves current behavior:
- dataset returns a `features` tensor from `vgg_feats.mat`
- model uses the existing `FeatureEncoder`
- decoder attends to memory shaped `(B, 1, embed_dim)`

#### ViT mode

This mode changes the image side only:
- dataset returns an image tensor after cache lookup / download / preprocessing
- model loads a pre-trained ViT-B/16 encoder
- the encoder returns a sequence of patch tokens plus the CLS token
- the model drops the CLS token for decoder memory by default and uses patch tokens as cross-attention memory
- a projection layer maps ViT hidden size `768` to decoder `embed_dim`
- decoder attends to memory shaped `(B, N, embed_dim)` where `N` is the number of patch tokens

This keeps the decoder unchanged while allowing richer image conditioning than the single-vector VGG baseline.

### Model Components

A unified captioning model will contain:
- `encoder_type` switch
- VGG path: existing `FeatureEncoder`
- ViT path: pre-trained ViT-B/16 backbone + linear projection layer
- shared decoder: token embedding, positional embedding, Transformer decoder, LM head

The decoder remains the same implementation in both modes.

## Data and Caching Design

### Dataset Root

The design continues to use Karpathy Flickr8k metadata from the existing dataset root.

### Image Cache

ViT mode reads source images from:
- `data/flickr_images/`

Cache rules:
- if image exists locally, use it
- otherwise download it from Flickr using metadata derived from `dataset.json`
- save successful downloads into the cache directory
- subsequent runs use the cached copy

### Download Failure Policy

Failed image downloads must not silently inject placeholder gray images into training.

Policy:
- retry a small fixed number of times per image request
- if download still fails, mark the sample as unavailable
- exclude unavailable samples from the ViT dataset rather than training on fake content
- log failures to a file under the run directory, for example `missing_images.txt`

This prevents poisoned training data and makes failures inspectable.

### Preprocessing

For ViT mode:
- train transforms: `RandomResizedCrop(224)`, `RandomHorizontalFlip`, normalization to ViT defaults
- val/test transforms: resize + center crop to `224`, same normalization

For VGG mode:
- no preprocessing changes

## Training Strategy

### Phase 1

Start with a stable low-risk setup:
- freeze the ViT backbone
- train only the projection layer and decoder
- use the same decoder hyperparameters as the current small baseline

This gives a direct encoder swap comparison with minimal optimization instability.

### Phase 2

After smoke validation and an initial full run:
- unfreeze the final ViT blocks
- fine-tune with a smaller learning rate for the encoder than for the decoder

This phase is optional for the first implementation but the code should be structured so it can be added cleanly.

### Optimizer Groups

When `encoder_type=vit`, use parameter groups:
- decoder and projection layer: base learning rate
- ViT encoder: reduced learning rate

When the encoder is frozen, only decoder and projection parameters are optimized.

### Initial Experiment Matrix

The first formal comparison is:
- `baseline_vgg_small`: existing VGG baseline
- `vit_small`: ViT encoder with the same decoder config

Shared decoder config:
- `embed_dim=128`
- `num_layers=2`
- `num_heads=4`

ViT mode should start with a smaller batch size than the VGG baseline, likely `16` or `32`, depending on memory.

## CLI and Config Changes

### New Arguments

Add:
- `--encoder_type {vgg,vit}`
- `--image_cache_dir` optional override, default `data/flickr_images`
- `--freeze_vit` boolean flag for the initial stable phase
- optional `--vit_model_name` if the implementation wants model selection, defaulting to a ViT-B/16 equivalent

### Config Persistence

Each run must persist enough information in `config.json` and checkpoint metadata to reload the correct architecture, including:
- encoder type
- decoder dimensions
- vocab bundle
- ViT freeze state
- image preprocessing assumptions if needed for evaluation reproducibility

## Output Artifacts

ViT experiments should preserve the same artifact contract as VGG runs:
- `config.json`
- `best_model.pt`
- `training_curve.png`
- `sample_captions.png`
- `sample_captions.txt`
- `test_results.json`

The run name should clearly distinguish the experiment, for example:
- `outputs/vit_small/`

## Evaluation and Comparison

Evaluation remains unchanged in structure:
- validation BLEU is used for best-checkpoint selection
- test BLEU is reported at the end
- sample captions are rendered after evaluation

Comparison rules:
- compare VGG and ViT runs with the same decoder size first
- do not claim encoder superiority from a single noisy run if scores are within expected variance
- use both BLEU and qualitative caption examples when discussing outcomes

## Error Handling

### Dataset Errors

- If Karpathy metadata is missing, fail fast with a clear path error.
- If ViT mode is requested and the image cache is incomplete, download missing images automatically.
- If some images remain unavailable after retries, exclude them and record them.

### Model Errors

- If the checkpoint architecture does not match CLI arguments, fail with a clear mismatch message.
- If `encoder_type=vit` but required dependencies are unavailable, fail fast with installation guidance.

### Runtime Risks

- ViT mode may exceed GPU memory; the first run should use a conservative batch size.
- The code should avoid hidden fallback behavior that produces silently degraded experiments.

## Testing Plan

### Regression Tests

Add tests that verify:
- `encoder_type=vit` dataset returns image tensors with expected shape semantics
- ViT encoder output projects to the decoder memory shape expected by the decoder
- checkpoint metadata distinguishes encoder modes and reloads the correct vocab and architecture
- download failure handling excludes bad samples rather than substituting placeholder images

### Smoke Test

Before any full ViT run:
- run a `vit_small` smoke test for `1` epoch
- confirm training, validation, checkpoint save, test evaluation, and sample caption generation all complete successfully

### Formal Validation

After smoke success:
- run the full `vit_small` experiment
- compare outputs against `baseline_vgg_small`

## Implementation Notes

The cleanest structure is to separate concerns:
- dataset logic chooses feature tensors or image tensors based on encoder mode
- model logic chooses VGG or ViT encoding path, but always emits decoder memory in a shared shape contract
- training loop remains mostly unchanged except for batch field selection and optional optimizer groups

This keeps the VGG path stable and minimizes regression risk in the existing baseline.

## Acceptance Criteria

The design is considered implemented successfully when all of the following are true:
- `train.py --encoder_type vgg` still behaves like the current baseline path
- `train.py --encoder_type vit` downloads or reuses cached images and trains without manual dataset restructuring
- a `vit_small` run completes end-to-end and writes the same output artifact set as the VGG run
- best-checkpoint evaluation works for both encoder types
- the project can compare `baseline_vgg_small` and `vit_small` using the same reporting flow

## Open Decisions Resolved In This Design

- Image source: automatic Flickr download with local cache
- Encoder comparison style: replace only the image encoder, keep the decoder comparable
- ViT memory representation: use patch-token sequence rather than a single CLS vector
- Failure handling: skip unresolvable images and log them instead of injecting placeholders
