# Phase 0 Pilot Baselines

These runs are frozen pilot baselines and must not be overwritten by formal study runs:

- `outputs/baseline_vgg_small`
- `outputs/baseline_vgg_small_best_eval`
- `outputs/vit_small`
- `outputs/vit_small_best_eval`

These four paths preserve both the original pilot run directories and the `_best_eval` snapshots. The table below reports only the `_best_eval` evaluation snapshots because those are the pilot-comparison checkpoints; the non-`_best_eval` directories remain preserved artifacts for sanity checks and qualitative examples.

## Pilot Metrics

| Run | Encoder | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 |
| --- | --- | ---: | ---: | ---: | ---: |
| `baseline_vgg_small_best_eval` | `vgg16-fc7-frozen` | 27.64 | 14.45 | 8.73 | 5.99 |
| `vit_small_best_eval` | `google/vit-base-patch16-224-in21k-patch-tokens` | 31.09 | 18.17 | 11.72 | 8.13 |

## Policy

- Formal experiments must use the `study_` prefix.
- Pilot runs remain available for sanity checks and qualitative examples.
- Final multi-seed tables must use only formal study runs.
