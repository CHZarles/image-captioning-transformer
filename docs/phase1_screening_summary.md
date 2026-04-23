# Phase 1 Screening Summary

This note records the completed `Phase 1` screening runs and the strategy selection used to move into the multi-seed extension.

## Completed Runs

| Run | Strategy | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | Mean epoch time | Peak GPU memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `study_vgg_na_small_s1` | `na` | 28.47 | 15.10 | 9.11 | 6.22 | 3.72 s | 634 MB |
| `study_vit_frozen_small_s1` | `frozen` | 30.41 | 17.33 | 10.80 | 7.40 | 191.49 s | 571 MB |
| `study_vit_partial_small_s1` | `partial` | 30.41 | 17.41 | 10.88 | 7.45 | 194.38 s | 1197 MB |
| `study_vit_full_small_s1` | `full` | 31.13 | 18.18 | 11.40 | 7.82 | 199.34 s | 3272 MB |

Source artifacts are stored in:

- `outputs/study_vgg_na_small_s1/`
- `outputs/study_vit_frozen_small_s1/`
- `outputs/study_vit_partial_small_s1/`
- `outputs/study_vit_full_small_s1/`

## Selection

The screening ranking is:

1. `full`
2. `partial`
3. `frozen`

The selection follows the project rule of comparing mean BLEU-4 first, then BLEU-3, then cost and stability when scores are close.

## Interpretation

- `ViT full` gives the best caption quality among the screened ViT strategies.
- `ViT partial` is close behind and uses much less memory than `full`.
- `ViT frozen` is the cheapest ViT setting and remains a useful cost baseline.
- VGG is still faster, but its caption quality is lower than all three ViT strategies in this screening pass.

## Next Step

The multi-seed extension is split into two tracked phases:

- `phase1_vit_extension`
  - `study_vit_full_small_s2`
  - `study_vit_full_small_s3`
  - `study_vit_partial_small_s2`
  - `study_vit_partial_small_s3`
- `phase1_vgg_extension`
  - `study_vgg_na_small_s2`
  - `study_vgg_na_small_s3`

This keeps the formal study matrix aligned with the design while still allowing ViT and VGG follow-up runs to be launched independently.
