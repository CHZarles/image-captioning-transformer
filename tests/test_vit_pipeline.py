import unittest
import types
import json
import tempfile
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from train import (
    CaptionTransformer,
    KarpathyFlickr8k,
    apply_vit_tuning_strategy,
    collate_fn,
    greedy_decode,
    parse_args,
    restore_args_from_checkpoint,
)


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

    @patch("train.ensure_local_image", return_value=None)
    def test_vit_dataset_falls_back_to_placeholder_when_cache_misses(self, _mock_cache):
        metadata = {
            "images": [
                {
                    "imgid": 0,
                    "split": "test",
                    "filename": "missing_photo.jpg",
                    "sentences": [{"tokens": ["a", "cat"]}],
                }
            ]
        }
        seen = {}

        def fake_transform(image):
            seen["size"] = image.size
            seen["mode"] = image.mode
            return torch.ones(3, 224, 224)

        ds = KarpathyFlickr8k(
            split="test",
            max_len=8,
            encoder_type="vit",
            metadata_override=metadata,
            image_transform=fake_transform,
            image_cache_dir="data/nonexistent-cache-for-test",
        )

        sample = ds[0]
        self.assertIn("pixel_values", sample)
        self.assertEqual(tuple(sample["pixel_values"].shape), (3, 224, 224))
        self.assertEqual(seen["size"], (224, 224))
        self.assertEqual(seen["mode"], "RGB")


class DummyViT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=768)
        self.proj = torch.nn.Linear(1, 1)

    def forward(self, pixel_values):
        batch = pixel_values.size(0)
        seq_len = 197
        hidden = torch.ones(batch, seq_len, 768)
        return types.SimpleNamespace(last_hidden_state=hidden)


class VitModelForwardTest(unittest.TestCase):
    @patch("train.ViTModel.from_pretrained", return_value=DummyViT())
    def test_vit_direct_constructor_keeps_backbone_trainable_by_default(self, _mock_vit):
        model = CaptionTransformer(
            vocab_size=32,
            embed_dim=128,
            nhead=4,
            num_layers=2,
            encoder_type="vit",
            vit_model_name="google/vit-base-patch16-224-in21k",
        )

        self.assertTrue(all(p.requires_grad for p in model.vit_backbone.parameters()))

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

    @patch("train.ViTModel.from_pretrained", return_value=DummyViT())
    def test_explicit_vit_tune_strategy_takes_precedence_over_freeze_flag(self, _mock_vit):
        model = CaptionTransformer(
            vocab_size=32,
            embed_dim=128,
            nhead=4,
            num_layers=2,
            encoder_type="vit",
            vit_model_name="google/vit-base-patch16-224-in21k",
            freeze_vit=True,
            vit_tune_strategy="full",
        )

        self.assertEqual(model.vit_tune_strategy, "full")
        self.assertTrue(all(p.requires_grad for p in model.vit_backbone.parameters()))

    @patch("train.ViTModel.from_pretrained", return_value=DummyViT())
    def test_legacy_freeze_vit_flag_defaults_to_frozen_strategy(self, _mock_vit):
        model = CaptionTransformer(
            vocab_size=32,
            embed_dim=128,
            nhead=4,
            num_layers=2,
            encoder_type="vit",
            vit_model_name="google/vit-base-patch16-224-in21k",
            freeze_vit=True,
        )

        self.assertEqual(model.vit_tune_strategy, "frozen")
        self.assertTrue(all(not p.requires_grad for p in model.vit_backbone.parameters()))


class DummyGreedyVitModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen_pixel_values = False

    def eval(self):
        return self

    def forward(self, features=None, decoder_input_ids=None, pixel_values=None):
        self.seen_pixel_values = pixel_values is not None
        batch, steps = decoder_input_ids.shape
        logits = torch.full((batch, steps, 6), -1e9)
        logits[:, -1, 2] = 0.0
        return logits


class DummyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))


class DummyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.ModuleList([DummyBlock() for _ in range(6)])


class DummyViTBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = DummyEncoder()
        self.layernorm = torch.nn.LayerNorm(1)


class VitConfigTest(unittest.TestCase):
    def test_parse_args_accepts_vit_tune_strategy_flags(self):
        args = parse_args([
            "--encoder_type", "vit",
            "--freeze_vit",
            "--image_cache_dir", "data/flickr_images",
            "--vit_model_name", "google/vit-base-patch16-224-in21k",
            "--vit_tune_strategy", "partial",
            "--vit_unfreeze_last_n", "3",
        ])

        self.assertEqual(args.encoder_type, "vit")
        self.assertTrue(args.freeze_vit)
        self.assertEqual(args.image_cache_dir, "data/flickr_images")
        self.assertEqual(args.vit_model_name, "google/vit-base-patch16-224-in21k")
        self.assertEqual(args.vit_tune_strategy, "partial")
        self.assertEqual(args.vit_unfreeze_last_n, 3)

    def test_parse_args_rejects_negative_vit_unfreeze_last_n(self):
        with self.assertRaises(SystemExit):
            parse_args([
                "--encoder_type", "vit",
                "--vit_unfreeze_last_n", "-1",
            ])

    def test_apply_vit_tuning_strategy_partial_unfreezes_last_blocks(self):
        vit = DummyViTBackbone()

        apply_vit_tuning_strategy(vit, strategy="partial", unfreeze_last_n=2)

        frozen_flags = [any(p.requires_grad for p in block.parameters()) for block in vit.encoder.layer]
        self.assertEqual(frozen_flags, [False, False, False, False, True, True])
        self.assertTrue(any(p.requires_grad for p in vit.layernorm.parameters()))

    def test_apply_vit_tuning_strategy_rejects_negative_unfreeze_count(self):
        vit = DummyViTBackbone()

        with self.assertRaises(ValueError):
            apply_vit_tuning_strategy(vit, strategy="partial", unfreeze_last_n=-1)

    def test_apply_vit_tuning_strategy_rejects_oversize_unfreeze_count(self):
        vit = DummyViTBackbone()

        with self.assertRaises(ValueError):
            apply_vit_tuning_strategy(vit, strategy="partial", unfreeze_last_n=99)

    def test_greedy_decode_accepts_pixel_values(self):
        model = DummyGreedyVitModel()
        pixel_values = torch.randn(1, 3, 224, 224)

        generated = greedy_decode(
            model,
            pixel_values=pixel_values,
            tokenizer=None,
            max_len=4,
            bos=1,
            eos=2,
        )

        self.assertTrue(model.seen_pixel_values)
        self.assertEqual(generated.tolist(), [[1, 2]])

    def test_restore_args_from_checkpoint_uses_vit_tune_strategy_and_config_fallback(self):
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
            "freeze_vit": True,
            "vit_tune_strategy": "partial",
            "vit_unfreeze_last_n": 2,
            "vit_model_name": "google/vit-base-patch16-224-in21k",
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "best_model.pt"
            checkpoint_path.write_bytes(b"stub")
            config_path = checkpoint_path.parent / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "embed_dim": 128,
                        "num_layers": 2,
                        "num_heads": 4,
                        "max_len": 48,
                    }
                )
            )

            restore_args_from_checkpoint(args, checkpoint, checkpoint_path=str(checkpoint_path))

        self.assertEqual(args.encoder_type, "vit")
        self.assertFalse(args.freeze_vit)
        self.assertEqual(args.vit_tune_strategy, "partial")
        self.assertEqual(args.vit_unfreeze_last_n, 2)
        self.assertEqual(args.embed_dim, 128)
        self.assertEqual(args.num_layers, 2)
        self.assertEqual(args.num_heads, 4)
        self.assertEqual(args.max_len, 48)

    def test_restore_args_from_checkpoint_falls_back_to_config_for_vit_fields(self):
        args = Namespace(
            encoder_type="vgg",
            freeze_vit=False,
            vit_model_name="google/vit-base-patch16-224-in21k",
            vit_tune_strategy="frozen",
            vit_unfreeze_last_n=1,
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
            "freeze_vit": True,
            "vit_model_name": "google/vit-base-patch16-224-in21k",
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "best_model.pt"
            checkpoint_path.write_bytes(b"stub")
            config_path = checkpoint_path.parent / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "vit_tune_strategy": "partial",
                        "vit_unfreeze_last_n": 4,
                        "embed_dim": 128,
                    }
                )
            )

            restore_args_from_checkpoint(args, checkpoint, checkpoint_path=str(checkpoint_path))

        self.assertEqual(args.encoder_type, "vit")
        self.assertFalse(args.freeze_vit)
        self.assertEqual(args.vit_tune_strategy, "partial")
        self.assertEqual(args.vit_unfreeze_last_n, 4)
        self.assertEqual(args.embed_dim, 128)

    def test_restore_args_from_checkpoint_canonicalizes_explicit_full_strategy_metadata(self):
        args = Namespace(
            encoder_type="vgg",
            freeze_vit=False,
            vit_model_name="google/vit-base-patch16-224-in21k",
            vit_tune_strategy=None,
            vit_unfreeze_last_n=1,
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
            "freeze_vit": True,
            "vit_tune_strategy": "full",
            "vit_unfreeze_last_n": 2,
            "vit_model_name": "google/vit-base-patch16-224-in21k",
        }

        restore_args_from_checkpoint(args, checkpoint)

        self.assertEqual(args.encoder_type, "vit")
        self.assertFalse(args.freeze_vit)
        self.assertEqual(args.vit_tune_strategy, "full")
        self.assertEqual(args.vit_unfreeze_last_n, 2)

    def test_restore_args_from_checkpoint_canonicalizes_vgg_strategy_to_na(self):
        args = Namespace(
            encoder_type="vit",
            freeze_vit=True,
            vit_model_name="google/vit-base-patch16-224-in21k",
            vit_tune_strategy="partial",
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
            "encoder_type": "vgg",
            "freeze_vit": True,
            "vit_tune_strategy": "partial",
            "vit_unfreeze_last_n": 2,
            "vit_model_name": "google/vit-base-patch16-224-in21k",
        }

        restore_args_from_checkpoint(args, checkpoint)

        self.assertEqual(args.encoder_type, "vgg")
        self.assertFalse(args.freeze_vit)
        self.assertEqual(args.vit_tune_strategy, "na")
        self.assertEqual(args.vit_unfreeze_last_n, 0)


if __name__ == "__main__":
    unittest.main()
