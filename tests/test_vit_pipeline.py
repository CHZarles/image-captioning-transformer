import unittest
import types
from unittest.mock import patch

import torch
from PIL import Image

from train import CaptionTransformer, KarpathyFlickr8k, collate_fn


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


if __name__ == "__main__":
    unittest.main()
