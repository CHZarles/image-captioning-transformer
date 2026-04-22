import os
import unittest

import torch
from PIL import Image

from train import KarpathyFlickr8k


class TrainRegressionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_ds = KarpathyFlickr8k(split="train", max_len=16)
        cls.val_ds = KarpathyFlickr8k(split="val", max_len=16)

    def test_val_features_use_global_imgid(self):
        sample = self.val_ds[0]
        imgid = self.val_ds.images[0]["imgid"]
        expected = torch.tensor(self.val_ds.features[imgid], dtype=torch.float32)
        self.assertTrue(torch.equal(sample["features"], expected))

    def test_dataset_accepts_shared_vocab_bundle(self):
        vocab_bundle = {
            "word2idx": self.train_ds.word2idx,
            "idx2word": self.train_ds.idx2word,
            "vocab_size": self.train_ds.vocab_size,
            "pad_token_id": self.train_ds.pad_token_id,
            "bos_token_id": self.train_ds.bos_token_id,
            "eos_token_id": self.train_ds.eos_token_id,
        }
        val_shared = KarpathyFlickr8k(split="val", max_len=16, vocab_bundle=vocab_bundle)
        self.assertEqual(val_shared.word2idx, self.train_ds.word2idx)
        self.assertEqual(val_shared.idx2word, self.train_ds.idx2word)
        self.assertEqual(val_shared.vocab_size, self.train_ds.vocab_size)

    def test_get_image_uses_pil_import(self):
        idx = 0
        fname = self.val_ds.images[idx]["filename"]
        cache_path = os.path.join(self.val_ds.image_cache_dir, fname)
        os.makedirs(self.val_ds.image_cache_dir, exist_ok=True)
        Image.new("RGB", (2, 2), color=(255, 0, 0)).save(cache_path)

        img = self.val_ds.get_image(idx)
        self.assertEqual(img.mode, "RGB")


if __name__ == "__main__":
    unittest.main()
