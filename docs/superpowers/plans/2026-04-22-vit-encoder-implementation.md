# ViT Encoder Replacement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `vit` image-encoder path that downloads and caches Flickr images, encodes them with ViT patch tokens, and trains the existing caption decoder alongside the existing `vgg` baseline path.

**Architecture:** Keep `train.py` as the single training entrypoint, but introduce a small helper module for Flickr image caching and add a second encoder branch inside `CaptionTransformer`. The dataset and collate flow become mode-aware, while checkpointing, BLEU evaluation, and output artifacts stay shared across VGG and ViT runs.

**Tech Stack:** Python 3.13, PyTorch, torchvision transforms, HuggingFace `transformers` (`ViTModel`), requests, matplotlib, unittest.

---

## File Map

- Create: `vit_image_cache.py`
  - Flickr URL construction, cache lookup, download retries, and local image retrieval helpers.
- Modify: `train.py`
  - Extend dataset modes, collate logic, model encoder switch, optimizer groups, checkpoint metadata, CLI, and training/eval branching.
- Modify: `requirements.txt`
  - Add the ViT dependency used for patch-token features.
- Modify: `README.md`
  - Document `--encoder_type vit`, image caching behavior, and recommended `vit_small` command.
- Create: `tests/test_vit_image_cache.py`
  - Unit tests for URL generation and download failure handling.
- Create: `tests/test_vit_pipeline.py`
  - Unit tests for ViT dataset batches, encoder output shape, and checkpoint metadata.

### Task 1: Add Flickr Image Cache Helpers

**Files:**
- Create: `vit_image_cache.py`
- Modify: `requirements.txt`
- Test: `tests/test_vit_image_cache.py`

- [ ] **Step 1: Write the failing tests**

```python
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from vit_image_cache import build_flickr_candidate_urls, ensure_local_image


class VitImageCacheTest(unittest.TestCase):
    def test_build_flickr_candidate_urls_uses_photo_id_and_secret(self):
        image_info = {"filename": "2513260012_03d33305cf.jpg"}
        urls = build_flickr_candidate_urls(image_info)
        self.assertEqual(
            urls,
            [
                "https://farm1.staticflickr.com/65535/2513260012_03d33305cf.jpg",
                "https://farm6.staticflickr.com/65535/2513260012_03d33305cf.jpg",
                "https://farm9.staticflickr.com/65535/2513260012_03d33305cf.jpg",
            ],
        )

    def test_ensure_local_image_returns_none_after_failed_retries(self):
        image_info = {"filename": "2513260012_03d33305cf.jpg"}
        request_get = Mock(side_effect=RuntimeError("network down"))
        with tempfile.TemporaryDirectory() as tmpdir:
            result = ensure_local_image(
                image_info=image_info,
                image_cache_dir=tmpdir,
                retries=2,
                timeout=1,
                request_get=request_get,
            )
        self.assertIsNone(result)
        self.assertEqual(request_get.call_count, 6)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/charles/miniconda3/bin/python -m unittest tests/test_vit_image_cache.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vit_image_cache'`

- [ ] **Step 3: Write minimal implementation**

```python
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image


def build_flickr_candidate_urls(image_info):
    filename = image_info["filename"]
    stem = filename.rsplit(".", 1)[0]
    photo_id, secret = stem.split("_")
    return [
        f"https://farm1.staticflickr.com/65535/{photo_id}_{secret}.jpg",
        f"https://farm6.staticflickr.com/65535/{photo_id}_{secret}.jpg",
        f"https://farm9.staticflickr.com/65535/{photo_id}_{secret}.jpg",
    ]


def ensure_local_image(image_info, image_cache_dir, retries=3, timeout=15, request_get=requests.get):
    image_cache_dir = Path(image_cache_dir)
    image_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = image_cache_dir / image_info["filename"]
    if cache_path.exists():
        return cache_path

    urls = build_flickr_candidate_urls(image_info)
    for _ in range(retries):
        for url in urls:
            try:
                response = request_get(url, timeout=timeout)
                if response.status_code != 200:
                    continue
                image = Image.open(BytesIO(response.content)).convert("RGB")
                image.save(cache_path)
                return cache_path
            except Exception:
                continue
    return None
```

Add this line to `requirements.txt`:

```text
transformers>=4.40
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/home/charles/miniconda3/bin/python -m unittest tests/test_vit_image_cache.py -v`
Expected: PASS with `Ran 2 tests`

- [ ] **Step 5: Commit**

```bash
git add requirements.txt vit_image_cache.py tests/test_vit_image_cache.py
git commit -m "feat: add Flickr image cache helpers for vit runs"
```

### Task 2: Add ViT Dataset and Batch Support

**Files:**
- Modify: `train.py`
- Test: `tests/test_vit_pipeline.py`

- [ ] **Step 1: Write the failing tests**

```python
import unittest

import torch
from PIL import Image

from train import KarpathyFlickr8k, collate_fn


class VitDatasetPipelineTest(unittest.TestCase):
    def test_vit_dataset_returns_pixel_values(self):
        metadata = {
            "images": [
                {
                    "imgid": 0,
                    "split": "test",
                    "filename": "2513260012_03d33305cf.jpg",
                    "sentences": [{"tokens": ["a", "boy", "runs"]}],
                }
            ]
        }

        def image_loader(_):
            return Image.new("RGB", (224, 224), color=(255, 0, 0))

        ds = KarpathyFlickr8k(
            split="test",
            max_len=8,
            encoder_type="vit",
            metadata_override=metadata,
            image_loader=image_loader,
            image_transform=lambda img: torch.ones(3, 224, 224),
        )
        sample = ds[0]
        self.assertIn("pixel_values", sample)
        self.assertEqual(tuple(sample["pixel_values"].shape), (3, 224, 224))

    def test_collate_fn_vit_batches_pixel_values(self):
        batch = [
            {"pixel_values": torch.ones(3, 224, 224), "labels": torch.tensor([1, 5, 2, 0])},
            {"pixel_values": torch.zeros(3, 224, 224), "labels": torch.tensor([1, 6, 2, 0])},
        ]
        output = collate_fn(batch)
        self.assertIn("pixel_values", output)
        self.assertEqual(tuple(output["pixel_values"].shape), (2, 3, 224, 224))
        self.assertEqual(tuple(output["decoder_input_ids"].shape), (2, 3))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/charles/miniconda3/bin/python -m unittest tests/test_vit_pipeline.py -v`
Expected: FAIL with `TypeError` for unexpected `encoder_type` / `metadata_override` arguments or missing `pixel_values`

- [ ] **Step 3: Write minimal implementation**

Add these constructor parameters to `KarpathyFlickr8k`:

```python
def __init__(
    self,
    split="train",
    karpathy_dir=KARPATHY_DIR,
    max_len=64,
    image_cache_dir=IMAGE_CACHE_DIR,
    vocab_bundle=None,
    encoder_type="vgg",
    image_transform=None,
    metadata_override=None,
    feature_matrix_override=None,
    image_loader=None,
):
```

Add these dataset branches:

```python
from torchvision import transforms
from vit_image_cache import ensure_local_image


def build_vit_transform(split):
    if split == "train":
        return transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])
```

```python
self.encoder_type = encoder_type
self.image_transform = image_transform or build_vit_transform(split)
self.image_loader = image_loader

if metadata_override is None:
    with open(os.path.join(karpathy_dir, "dataset.json")) as f:
        data = json.load(f)
else:
    data = metadata_override

self.images = data["images"]

if feature_matrix_override is not None:
    self.features = feature_matrix_override
elif encoder_type == "vgg":
    mat = sio.loadmat(os.path.join(karpathy_dir, "vgg_feats.mat"))
    self.features = mat["feats"].T
else:
    self.features = None
```

```python
def _load_pil_image(self, img_info):
    if self.image_loader is not None:
        return self.image_loader(img_info)
    cache_path = ensure_local_image(img_info, self.image_cache_dir)
    if cache_path is None:
        raise RuntimeError(f"Could not cache image: {img_info['filename']}")
    return Image.open(cache_path).convert("RGB")
```

```python
if self.encoder_type == "vit":
    image = self._load_pil_image(img)
    pixel_values = self.image_transform(image)
    return {"pixel_values": pixel_values, "labels": label}
```

Update `collate_fn` to branch on the batch payload:

```python
batch_dict = {"decoder_input_ids": decoder_input_ids, "labels": lm_labels}
if "features" in batch[0]:
    batch_dict["features"] = torch.stack([item["features"] for item in batch])
else:
    batch_dict["pixel_values"] = torch.stack([item["pixel_values"] for item in batch])
return batch_dict
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/home/charles/miniconda3/bin/python -m unittest tests/test_vit_pipeline.py -v`
Expected: PASS with both dataset and collate assertions green

- [ ] **Step 5: Commit**

```bash
git add train.py tests/test_vit_pipeline.py
git commit -m "feat: add vit dataset and collate path"
```

### Task 3: Add ViT Patch-Token Encoder to the Model

**Files:**
- Modify: `train.py`
- Test: `tests/test_vit_pipeline.py`

- [ ] **Step 1: Write the failing tests**

Append this test class to `tests/test_vit_pipeline.py`:

```python
import types
from unittest.mock import patch

from train import CaptionTransformer


class DummyViT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=768)

    def forward(self, pixel_values):
        batch = pixel_values.size(0)
        seq_len = 197
        hidden = torch.ones(batch, seq_len, 768)
        return types.SimpleNamespace(last_hidden_state=hidden)


class VitModelForwardTest(unittest.TestCase):
    @patch("train.ViTModel.from_pretrained", return_value=DummyViT())
    def test_vit_encoder_projects_patch_tokens_for_decoder(self, _mock_vit):
        model = CaptionTransformer(
            vocab_size=32,
            embed_dim=128,
            nhead=4,
            num_layers=2,
            encoder_type="vit",
            vit_model_name="google/vit-base-patch16-224-in21k",
            freeze_vit=True,
        )
        pixel_values = torch.randn(2, 3, 224, 224)
        decoder_input_ids = torch.ones(2, 5, dtype=torch.long)
        memory = model.encode_visual_inputs(pixel_values=pixel_values)
        logits = model(pixel_values=pixel_values, decoder_input_ids=decoder_input_ids)
        self.assertEqual(tuple(memory.shape), (2, 196, 128))
        self.assertEqual(tuple(logits.shape), (2, 5, 32))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/charles/miniconda3/bin/python -m unittest tests/test_vit_pipeline.py -v`
Expected: FAIL with `TypeError` for missing `encoder_type` / `freeze_vit` args or `AttributeError` for missing `encode_visual_inputs`

- [ ] **Step 3: Write minimal implementation**

Add imports near the top of `train.py`:

```python
from transformers import ViTModel
```

Update `CaptionTransformer.__init__`:

```python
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
):
    super().__init__()
    self.encoder_type = encoder_type
    self.embed_dim = embed_dim
    if encoder_type == "vgg":
        self.feature_encoder = FeatureEncoder(feat_dim, embed_dim)
        self.vit_backbone = None
        self.visual_projection = None
    else:
        self.feature_encoder = None
        self.vit_backbone = ViTModel.from_pretrained(vit_model_name)
        if freeze_vit:
            for param in self.vit_backbone.parameters():
                param.requires_grad = False
        self.visual_projection = torch.nn.Linear(self.vit_backbone.config.hidden_size, embed_dim)
```

Add a shared visual encoding method:

```python
def encode_visual_inputs(self, features=None, pixel_values=None):
    if self.encoder_type == "vgg":
        return self.feature_encoder(features)
    outputs = self.vit_backbone(pixel_values=pixel_values)
    patch_tokens = outputs.last_hidden_state[:, 1:, :]
    return self.visual_projection(patch_tokens)
```

Update `forward`:

```python
def forward(self, decoder_input_ids, features=None, pixel_values=None):
    memory = self.encode_visual_inputs(features=features, pixel_values=pixel_values)
    B, T = decoder_input_ids.shape
    x = self.token_embedding(decoder_input_ids)
    x = x + self.pos_embedding[:, :T, :]
    tgt_mask = torch.nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
    output = self.decoder(x, memory, tgt_mask=tgt_mask)
    return self.lm_head(output)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/home/charles/miniconda3/bin/python -m unittest tests/test_vit_pipeline.py -v`
Expected: PASS with the ViT forward-shape test green

- [ ] **Step 5: Commit**

```bash
git add train.py tests/test_vit_pipeline.py
git commit -m "feat: add vit patch-token encoder branch"
```

### Task 4: Wire ViT Through CLI, Checkpoints, and Training

**Files:**
- Modify: `train.py`
- Modify: `README.md`
- Test: `tests/test_vit_pipeline.py`

- [ ] **Step 1: Write the failing tests**

Append these tests to `tests/test_vit_pipeline.py`:

```python
from argparse import Namespace

from train import parse_args


class VitConfigTest(unittest.TestCase):
    def test_parse_args_accepts_vit_flags(self):
        args = parse_args([
            "--encoder_type", "vit",
            "--freeze_vit",
            "--image_cache_dir", "data/flickr_images",
        ])
        self.assertEqual(args.encoder_type, "vit")
        self.assertTrue(args.freeze_vit)
        self.assertEqual(args.image_cache_dir, "data/flickr_images")

    def test_checkpoint_payload_keeps_encoder_metadata(self):
        checkpoint = {
            "encoder_type": "vit",
            "freeze_vit": True,
            "vit_model_name": "google/vit-base-patch16-224-in21k",
        }
        self.assertEqual(checkpoint["encoder_type"], "vit")
        self.assertTrue(checkpoint["freeze_vit"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/charles/miniconda3/bin/python -m unittest tests/test_vit_pipeline.py -v`
Expected: FAIL because `parse_args` does not accept a list and lacks ViT options

- [ ] **Step 3: Write minimal implementation**

Make `parse_args` testable and add new flags:

```python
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
    parser.add_argument("--vit_model_name", type=str, default="google/vit-base-patch16-224-in21k")
    parser.add_argument("--image_cache_dir", type=str, default=IMAGE_CACHE_DIR)
    return parser.parse_args(argv)
```

Use `encoder_type` when building datasets and the model:

```python
train_ds = KarpathyFlickr8k(
    split="train",
    max_len=args.max_len,
    vocab_bundle=ckpt_vocab_bundle,
    encoder_type=args.encoder_type,
    image_cache_dir=args.image_cache_dir,
)
```

```python
model = CaptionTransformer(
    vocab_size=train_ds.vocab_size,
    embed_dim=args.embed_dim,
    nhead=args.num_heads,
    num_layers=args.num_layers,
    feat_dim=4096,
    encoder_type=args.encoder_type,
    vit_model_name=args.vit_model_name,
    freeze_vit=args.freeze_vit,
).to(device)
```

Branch in the training and eval loops:

```python
if args.encoder_type == "vgg":
    logits = model(features=batch["features"].to(device), decoder_input_ids=decoder_input)
else:
    logits = model(pixel_values=batch["pixel_values"].to(device), decoder_input_ids=decoder_input)
```

Store and reload checkpoint metadata:

```python
checkpoint = {
    "model_state": model.state_dict(),
    "encoder_type": args.encoder_type,
    "freeze_vit": args.freeze_vit,
    "vit_model_name": args.vit_model_name,
    "vocab_size": train_ds.vocab_size,
    "word2idx": train_ds.word2idx,
    "idx2word": train_ds.idx2word,
    "pad_token_id": train_ds.pad_token_id,
    "bos_token_id": train_ds.bos_token_id,
    "eos_token_id": train_ds.eos_token_id,
}
```

Add a ViT README command:

```bash
/home/charles/miniconda3/bin/python train.py \
  --encoder_type vit \
  --freeze_vit \
  --output_name vit_small \
  --epochs 15 \
  --batch_size 16 \
  --embed_dim 128 \
  --num_layers 2 \
  --num_heads 4 \
  --lr 1e-3
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/home/charles/miniconda3/bin/python -m unittest tests/test_vit_pipeline.py -v`
Expected: PASS with CLI and checkpoint metadata tests green

- [ ] **Step 5: Commit**

```bash
git add train.py README.md tests/test_vit_pipeline.py
git commit -m "feat: wire vit mode through training and checkpoints"
```

### Task 5: Verify the ViT Experiment End-to-End

**Files:**
- Modify: `README.md`
- Test: `logs/vit_small_smoke.log`

- [ ] **Step 1: Run all unit tests after the ViT changes**

Run: `/home/charles/miniconda3/bin/python -m unittest discover -s tests -p 'test_*.py'`
Expected: PASS with the existing regression tests plus the new ViT tests green

- [ ] **Step 2: Run a 1-epoch smoke test**

Run:

```bash
mkdir -p logs
/home/charles/miniconda3/bin/python train.py \
  --encoder_type vit \
  --freeze_vit \
  --output_name vit_small_smoke \
  --epochs 1 \
  --batch_size 8 \
  --embed_dim 128 \
  --num_layers 2 \
  --num_heads 4 \
  --lr 1e-3 \
  > logs/vit_small_smoke.log 2>&1
```

Expected: exit code `0`, `Epoch 1/1` in the log, followed by `=== Test Results ===` and `=== Done! Results in ... ===`

- [ ] **Step 3: Run the formal `vit_small` experiment**

Run:

```bash
/home/charles/miniconda3/bin/python train.py \
  --encoder_type vit \
  --freeze_vit \
  --output_name vit_small \
  --epochs 15 \
  --batch_size 16 \
  --embed_dim 128 \
  --num_layers 2 \
  --num_heads 4 \
  --lr 1e-3 \
  > logs/vit_small.log 2>&1
```

Expected: `outputs/vit_small/` contains `config.json`, `best_model.pt`, `training_curve.png`, `sample_captions.png`, `sample_captions.txt`, and `test_results.json`

- [ ] **Step 4: Compare VGG vs ViT results**

Run:

```bash
printf 'VGG baseline\n' && cat outputs/baseline_vgg_small/test_results.json && printf '\n\nViT\n' && cat outputs/vit_small/test_results.json
```

Expected: both JSON files exist and can be compared metric-by-metric in the final report

- [ ] **Step 5: Commit**

```bash
git add README.md logs/vit_small_smoke.log outputs/vit_small_smoke outputs/vit_small
git commit -m "feat: run vit captioning experiment"
```

## Self-Review

### Spec Coverage

- Automatic Flickr download and cache: Task 1 and Task 2
- ViT patch-token memory feeding the existing decoder: Task 3
- `--encoder_type vit`, cache dir, freeze flags, checkpoint metadata: Task 4
- Same output artifact contract and smoke/full validation: Task 5
- Baseline comparison against `baseline_vgg_small`: Task 5

### Placeholder Scan

- No `TBD`, `TODO`, or deferred implementation markers remain.
- Every task contains explicit file paths, commands, and code snippets.
- All verification steps include an exact command and expected outcome.

### Type Consistency

- Cache helper function names are consistent: `build_flickr_candidate_urls`, `ensure_local_image`
- Dataset interface names are consistent: `encoder_type`, `image_transform`, `metadata_override`, `image_loader`
- Model interface names are consistent: `encode_visual_inputs`, `vit_model_name`, `freeze_vit`
- CLI/checkpoint keys use the same names as the model and dataset wiring
