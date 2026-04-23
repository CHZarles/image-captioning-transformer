# Phase 3 Minimal Extension Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the minimal post-Phase-2 study extension for `ViT partial + large` so the project can isolate whether the large decoder underperforms only under full fine-tuning.

**Architecture:** Reuse the existing manifest-driven study workflow. Add a single new phase to `configs/study_manifest.json`, update study documentation to explain why this phase exists, and verify the new phase through the existing manifest tests and rendered commands.

**Tech Stack:** Python 3, JSON manifest, unittest, markdown docs.

---

### Task 1: Add the new manifest phase

**Files:**
- Modify: `configs/study_manifest.json`
- Test: `tests/test_study_manifest.py`

- [ ] **Step 1: Keep the failing manifest test in place**

Run: `python3 -m unittest tests.test_study_manifest.StudyManifestTest.test_default_manifest_includes_phase3_min_extension_runs -v`
Expected: FAIL because `phase3_min_extension` is not yet present in `configs/study_manifest.json`

- [ ] **Step 2: Add the three Phase 3 runs**

Add these entries to `configs/study_manifest.json`:

```json
{
  "phase": "phase3_min_extension",
  "run_name": "study_vit_partial_large_s1",
  "encoder_type": "vit",
  "vit_tune_strategy": "partial",
  "vit_unfreeze_last_n": 3,
  "decoder_size_tag": "large",
  "embed_dim": 256,
  "num_layers": 4,
  "num_heads": 8,
  "epochs": 15,
  "batch_size": 16,
  "seed": 1,
  "lr_decoder": 0.001,
  "lr_backbone": 0.00001,
  "image_cache_dir": "data/Flicker8k_Dataset"
}
```

Repeat for seeds `2` and `3`, keeping all other fields identical.

- [ ] **Step 3: Re-run the targeted test**

Run: `python3 -m unittest tests.test_study_manifest.StudyManifestTest.test_default_manifest_includes_phase3_min_extension_runs -v`
Expected: PASS

### Task 2: Document why the new phase exists

**Files:**
- Modify: `README.md`
- Modify: `docs/phase2_decoder_capacity_summary.md`

- [ ] **Step 1: Update the README study workflow**

Add `phase3_min_extension` to the render examples and describe it as the minimal follow-up that compares `ViT partial + large` against the completed `ViT full + large` runs.

- [ ] **Step 2: Update the Phase 2 summary**

Add one short section stating that Phase 3 is the minimal next step because it isolates the interaction between decoder size and fine-tuning strategy without introducing new hyperparameters.

- [ ] **Step 3: Review the docs diff**

Run: `git diff -- README.md docs/phase2_decoder_capacity_summary.md`
Expected: only the Phase 3 explanation and command example changes appear

### Task 3: Verify the workflow and commit

**Files:**
- Modify: `configs/study_manifest.json`
- Modify: `README.md`
- Modify: `docs/phase2_decoder_capacity_summary.md`
- Modify: `tests/test_study_manifest.py`

- [ ] **Step 1: Run focused test coverage**

Run: `python3 -m unittest tests.test_study_manifest -v`
Expected: PASS

- [ ] **Step 2: Render the new commands**

Run: `python3 render_study_commands.py --phase phase3_min_extension`
Expected: exactly three commands, each targeting one of `study_vit_partial_large_s1/s2/s3`

- [ ] **Step 3: Commit**

```bash
git add configs/study_manifest.json README.md docs/phase2_decoder_capacity_summary.md \
  docs/superpowers/specs/2026-04-23-phase3-min-extension-design.md \
  docs/superpowers/plans/2026-04-23-phase3-min-extension.md \
  tests/test_study_manifest.py
git commit -m "feat: add minimal phase3 partial-large study"
```
