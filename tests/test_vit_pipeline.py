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


if __name__ == "__main__":
    unittest.main()
