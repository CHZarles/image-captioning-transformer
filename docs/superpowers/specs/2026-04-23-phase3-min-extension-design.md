# Phase 3 Minimal Extension Design

## Goal

Add the smallest follow-up experiment that still answers an open research question from Phase 2: whether the larger decoder only fails under `ViT full`, or whether it also fails under `ViT partial`.

## Scope

Included:

- three new study runs:
  - `study_vit_partial_large_s1`
  - `study_vit_partial_large_s2`
  - `study_vit_partial_large_s3`
- manifest-based command generation for the new phase
- manifest tests that ensure the new phase is present and selectable

Excluded:

- changing learning rates
- changing decoder depth or width
- adding new encoders
- changing evaluation metrics

## Expected Result

The new phase should reuse the existing `large` decoder configuration and only switch the ViT tuning strategy from `full` to `partial`.

This keeps the comparison focused on one variable:

- `ViT full + large`
- `ViT partial + large`

## Success Criteria

- `render_study_commands.py --phase phase3_min_extension` prints exactly three commands
- the commands point at `study_vit_partial_large_s1/s2/s3`
- unit tests cover the new manifest phase
