# Phase 2 Decoder Capacity Summary

This note records the completed Phase 2 runs of the caption ablation study and the conclusions drawn from them.

## Completed Runs

Phase 2 compared the large decoder against the already selected Phase 1 strategies.

| Run group | Seeds | Mean BLEU-4 | Std BLEU-4 | Mean epoch time | Mean peak GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| `vgg + na + large` | 3 | 5.87 | 0.10 | 5.76 s | 945 MB |
| `vit + full + large` | 3 | 6.82 | 0.11 | 179.10 s | 3433 MB |
| `vit + full + small` | 3 | 7.78 | 0.09 | 191.83 s | 3272 MB |
| `vit + partial + small` | 3 | 7.57 | 0.09 | 185.95 s | 1197 MB |

Per-run BLEU-4 values:

| Run | BLEU-4 |
| --- | ---: |
| `study_vgg_na_large_s1` | 5.99 |
| `study_vgg_na_large_s2` | 5.75 |
| `study_vgg_na_large_s3` | 5.86 |
| `study_vit_full_large_s1` | 6.91 |
| `study_vit_full_large_s2` | 6.67 |
| `study_vit_full_large_s3` | 6.87 |

## Interpretation

- The large decoder did not improve performance on this dataset under the current training setup.
- The best overall result remains `ViT + full fine-tuning + small decoder`.
- Compared with the VGG baseline, ViT still gives a clear quality gain, but the larger decoder does not recover the gap introduced by switching to a stronger encoder.
- The large decoder also increases parameter count and memory use, so the cost/performance tradeoff is worse than the small decoder in this study.

## Research Conclusion

Phase 2 is sufficient to support the following claim:

- the main quality gain comes from using a stronger encoder and enabling ViT fine-tuning

It is not sufficient to claim that decoder scaling is a useful general strategy here, because the current results show a negative outcome for `large` in both the VGG and ViT-full settings.

## Next Minimal Experiment

The smallest follow-up that still answers an open research question is:

- `ViT + partial + large`

This preserves the encoder and decoder size while changing only the fine-tuning strategy, which isolates whether the large decoder failure is tied specifically to full fine-tuning.

This follow-up is tracked as `phase3_min_extension` in the study manifest and intentionally does not change learning rates, decoder size, or dataset settings.
