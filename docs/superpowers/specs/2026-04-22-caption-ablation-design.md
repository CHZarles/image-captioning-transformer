# Caption Ablation Study Design

## Summary

This document defines the formal course-project study that extends the current image captioning repo from a baseline comparison into a structured ablation study. The study focuses on three factors:

1. visual encoder choice
2. ViT fine-tuning strategy
3. decoder capacity

The project goal is no longer just to show that ViT outperforms VGG on Flickr8k. The goal is to determine where the improvement comes from, what computational cost it introduces, and how sensitive the system is to key hyperparameters.

## Problem Statement

The course project needs to satisfy three requirements at once:

1. apply relevant machine learning techniques to an interesting problem
2. analyze the techniques, including complexity and hyperparameter sensitivity
3. evaluate the techniques with quantitative metrics and clear experimental comparisons

The current repo already supports two captioning pipelines:

- `VGG features + Transformer decoder`
- `ViT patch tokens + Transformer decoder`

Pilot results already show that ViT is stronger than VGG on Flickr8k:

- VGG pilot best eval: BLEU-4 `5.99`
- ViT pilot best eval: BLEU-4 `8.13`

This is enough to motivate a deeper study, but not enough to explain the source of the improvement. The formal project therefore asks:

1. Does performance improve mainly because the encoder is stronger?
2. Does performance improve mainly because the decoder becomes larger?
3. Does performance improve mainly because the ViT backbone is fine-tuned?
4. Are the gains worth the extra training cost, memory cost, and tuning sensitivity?

## Scope

The study stays within the existing Flickr8k captioning task and the existing Transformer-decoder architecture family.

Included:

- VGG baseline path
- ViT encoder path
- frozen, partial, and full ViT tuning strategies
- small and large decoder settings
- BLEU-based evaluation
- optional CIDEr and ROUGE-L if implemented cleanly
- training cost, memory cost, and sensitivity analysis

Excluded:

- adding unrelated backbones such as Swin, CLIP, or ConvNeXt
- moving to a larger dataset such as COCO during this study
- mixing in unrelated decoding research such as beam-search-only ablations
- broad augmentation or loss-function research in the same project

These exclusions keep the study focused enough to support a single clean report.

## Baseline Preservation

Existing outputs are treated as phase-0 pilot baselines and must not be overwritten:

- `outputs/baseline_vgg_small`
- `outputs/baseline_vgg_small_best_eval`
- `outputs/vit_small`
- `outputs/vit_small_best_eval`
- related logs and the notebook demo

These artifacts remain useful for:

- motivating the formal study
- qualitative comparisons
- sanity checks during future development

All formal study runs will use new names with the `study_` prefix so the pilot results remain intact.

## Research Axes

### Encoder Axis

- `vgg`
- `vit`

### ViT Tuning Axis

- `frozen`: ViT backbone fully frozen, only projection and decoder train
- `partial`: only the last `n` ViT blocks and final normalization layers train
- `full`: all ViT backbone parameters train

For VGG, tuning strategy is recorded as `na` because the repo uses pre-extracted VGG features rather than a trainable image backbone.

### Decoder Capacity Axis

Two decoder configurations are fixed for the study:

- `small`
  - `embed_dim=128`
  - `num_layers=2`
  - `num_heads=4`
- `large`
  - `embed_dim=256`
  - `num_layers=4`
  - `num_heads=8`

Fixing these two configurations prevents decoder size from turning into an unconstrained search problem.

## Experimental Design

### Naming Convention

All formal experiments use this output naming format:

`study_<encoder>_<ft>_<decoder>_s<seed>`

Examples:

- `study_vgg_na_small_s1`
- `study_vit_frozen_small_s1`
- `study_vit_partial_large_s2`

This naming convention will be reused consistently across:

- `outputs/`
- `logs/`
- result summaries
- final tables and charts

### Phase 1: Encoder and Fine-Tuning Study

Phase 1 fixes the decoder to `small` and focuses on encoder quality and tuning strategy.

Initial screening runs:

1. `study_vgg_na_small_s1`
2. `study_vit_frozen_small_s1`
3. `study_vit_partial_small_s1`
4. `study_vit_full_small_s1`

After the first four runs, choose the top two ViT tuning strategies using BLEU-4 as the primary criterion. Then expand those strategies to three seeds:

5. `study_vgg_na_small_s2`
6. `study_vgg_na_small_s3`
7. `study_vit_<top1>_small_s2`
8. `study_vit_<top1>_small_s3`
9. `study_vit_<top2>_small_s2`
10. `study_vit_<top2>_small_s3`

Here, `<top1>` and `<top2>` are not open-ended placeholders. They are defined by Phase 1 screening results using the ranking rule in this document: mean BLEU-4 first, then mean BLEU-3, then lower cost and lower variance when scores are nearly tied.

Phase 1 answers:

- encoder gain: `VGG -> ViT frozen`
- fine-tuning gain: `ViT frozen -> ViT partial/full`
- strategy stability across seeds

### Phase 2: Decoder Capacity Study

Phase 2 uses the best ViT strategy from Phase 1 and studies decoder scaling.

Core runs:

11. `study_vgg_na_large_s1`
12. `study_vgg_na_large_s2`
13. `study_vgg_na_large_s3`
14. `study_vit_<best>_large_s1`
15. `study_vit_<best>_large_s2`
16. `study_vit_<best>_large_s3`

Optional extension if resources allow:

17. `study_vit_<second_best>_large_s1`
18. `study_vit_<second_best>_large_s2`
19. `study_vit_<second_best>_large_s3`

Here, `<best>` and `<second_best>` refer to the best and second-best ViT tuning strategies after the full Phase 1 comparison, not arbitrary post hoc choices.

Phase 2 answers:

- decoder gain for VGG
- decoder gain for the best ViT strategy
- whether a larger decoder amplifies encoder advantages or narrows them

## Evaluation Plan

### Primary Metrics

- primary ranking metric: mean BLEU-4 across three seeds
- secondary metrics: mean BLEU-1, BLEU-2, BLEU-3
- stability metrics: standard deviation of BLEU-4 and BLEU-3

### Optional Additional Metrics

If implemented without destabilizing the codebase:

- CIDEr
- ROUGE-L

BLEU alone is enough to complete the project, but CIDEr would strengthen the captioning evaluation story.

### Qualitative Evaluation

The notebook demo remains the main qualitative tool. It should show:

- side-by-side captions for VGG and ViT
- examples where fine-tuning helps or hurts
- examples where the larger decoder improves detail or fluency

### Ranking Rule

Model comparisons follow this decision rule:

1. rank by mean BLEU-4
2. if nearly tied, inspect mean BLEU-3
3. if still nearly tied, prefer the model with lower training cost, lower memory use, and lower run-to-run variance

This prevents overclaiming based on tiny score differences.

## Complexity and Cost Analysis

The report will include both theoretical and empirical analysis.

### Theoretical Analysis

- VGG uses pre-extracted global features, so cross-attention memory is short
- ViT uses patch tokens, so cross-attention memory is much longer
- larger decoders increase decoder-side compute and memory cost
- full fine-tuning increases backward-pass cost through the entire ViT backbone

The writeup should explicitly connect visual token count and model depth to computational cost.

### Empirical Cost Metrics

Each formal run should record:

- mean epoch time
- total training time
- peak GPU memory
- total parameter count
- trainable parameter count
- inference time per image or per batch if feasible

These metrics will support plots such as:

- BLEU-4 vs epoch time
- BLEU-4 vs peak memory

## Hyperparameter Sensitivity Plan

Hyperparameter sensitivity should be targeted, not exhaustive.

The main sensitivity study will focus on learning rate for the best VGG and best ViT configurations among the formal study runs.

Recommended sweeps:

- for VGG and ViT frozen/partial:
  - `1e-3`
  - `3e-4`
  - `1e-4`
- for ViT full:
  - `1e-4`
  - `5e-5`
  - `1e-5`

Sensitivity runs do not need three full seeds. A shorter sweep is acceptable if it is clearly presented as a trend analysis rather than a final ranking benchmark.

## Required Implementation Changes

The study requires a small set of focused repo changes:

1. add a unified interface for ViT tuning strategy
   - `--vit_tune_strategy frozen|partial|full`
   - `--vit_unfreeze_last_n <int>`
2. add optimizer parameter groups
   - decoder/projection parameters use decoder LR
   - ViT backbone parameters use backbone LR
3. save richer run metadata
   - seed, strategy, decoder tag, parameter counts, timing, memory
4. add a result summarization script
   - scan study outputs
   - aggregate metrics into CSV
   - generate summary figures

These changes should not rewrite the repo architecture. The current single-entry training script remains the main execution path.

## Execution Strategy

The study will eventually run on a remote server, but execution should remain staged:

1. preserve the current pilot baselines
2. implement tuning-strategy and metadata support
3. run smoke tests
4. run Phase 1 screening
5. choose top ViT strategies
6. run Phase 1 multi-seed confirmation
7. run Phase 2 decoder-capacity experiments
8. run learning-rate sensitivity study
9. aggregate results into tables and charts

Each run must produce:

- a unique `study_*` output directory
- a matching `logs/<run_name>.log`
- configuration metadata sufficient to reconstruct the run

## Risks and Mitigations

### Risk: Too Many Variables

Mitigation:

- keep the study within encoder, tuning strategy, and decoder size
- do not add new backbones or new datasets midstream

### Risk: Fine-Tuning Instability

Mitigation:

- support smaller backbone learning rates
- stage runs with smoke tests first
- record seed variance rather than relying on single-run claims

### Risk: Results Become Hard to Summarize

Mitigation:

- fixed naming convention
- fixed decoder definitions
- summary script rather than manual notebook-based aggregation

## Expected Outcome

If executed as designed, the project will support a report that answers:

1. whether encoder quality or decoder capacity matters more for this task
2. how much extra performance fine-tuning actually buys
3. what computational trade-offs accompany the best-performing models
4. which configurations are most sensitive to learning-rate choices

That outcome fits the course requirement well because it combines:

- a concrete machine learning task
- multiple relevant model families and training strategies
- quantitative evaluation
- cost and sensitivity analysis

## Success Criteria

The study is considered successful if it delivers:

1. a clean multi-seed comparison for the selected Phase 1 and Phase 2 runs
2. at least one clear conclusion about encoder gain, fine-tuning gain, and decoder gain
3. at least one cost-performance figure
4. at least one hyperparameter sensitivity figure
5. a reproducible result summary pipeline suitable for the final report
