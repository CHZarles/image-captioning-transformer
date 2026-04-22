import unittest
from argparse import Namespace

import torch

from train import (
    build_optimizer,
    build_run_metadata,
    count_parameters,
    parse_args,
)


class DummyStudyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vit_backbone = torch.nn.Sequential(
            torch.nn.Linear(4, 4),
            torch.nn.Linear(4, 2),
        )
        self.decoder_head = torch.nn.Linear(4, 3)
        self.frozen_bias = torch.nn.Parameter(torch.ones(5), requires_grad=False)


class StudyRuntimeTest(unittest.TestCase):
    def test_build_optimizer_splits_decoder_and_backbone_learning_rates(self):
        model = DummyStudyModel()
        model.vit_backbone[1].weight.requires_grad = False

        args = Namespace(lr_decoder=1e-3, lr_backbone=1e-5)

        optimizer = build_optimizer(model, args)

        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertEqual(len(optimizer.param_groups), 2)

        decoder_group, backbone_group = optimizer.param_groups
        self.assertEqual(decoder_group["lr"], 1e-3)
        self.assertEqual(backbone_group["lr"], 1e-5)
        self.assertEqual(decoder_group["weight_decay"], 0.01)
        self.assertEqual(backbone_group["weight_decay"], 0.01)

        decoder_params = {id(p) for p in decoder_group["params"]}
        backbone_params = {id(p) for p in backbone_group["params"]}

        self.assertIn(id(model.decoder_head.weight), decoder_params)
        self.assertIn(id(model.decoder_head.bias), decoder_params)
        self.assertIn(id(model.vit_backbone[0].weight), backbone_params)
        self.assertIn(id(model.vit_backbone[0].bias), backbone_params)
        self.assertNotIn(id(model.vit_backbone[1].weight), backbone_params)
        self.assertNotIn(id(model.frozen_bias), decoder_params | backbone_params)

    def test_count_parameters_returns_total_and_trainable_counts(self):
        model = DummyStudyModel()

        total_params, trainable_params = count_parameters(model)

        self.assertEqual(total_params, 50)
        self.assertEqual(trainable_params, 45)

    def test_build_run_metadata_returns_study_fields(self):
        args = Namespace(
            output_name="study-run",
            encoder_type="vit",
            vit_tune_strategy="partial",
            vit_unfreeze_last_n=2,
            decoder_size_tag="large",
            seed=7,
            lr_decoder=5e-4,
            lr_backbone=2e-5,
        )

        metadata = build_run_metadata(
            args,
            total_params=1234,
            trainable_params=456,
            epoch_times=[12.0, 18.0],
            total_train_time=35.0,
            peak_gpu_memory_mb=789.5,
        )

        self.assertEqual(
            metadata,
            {
                "run_name": "study-run",
                "encoder_type": "vit",
                "vit_tune_strategy": "partial",
                "vit_unfreeze_last_n": 2,
                "decoder_size_tag": "large",
                "seed": 7,
                "lr_decoder": 5e-4,
                "lr_backbone": 2e-5,
                "total_params": 1234,
                "trainable_params": 456,
                "epoch_times_sec": [12.0, 18.0],
                "mean_epoch_time_sec": 15.0,
                "total_train_time_sec": 35.0,
                "peak_gpu_memory_mb": 789.5,
            },
        )

    def test_build_run_metadata_uses_zero_mean_for_empty_epoch_times(self):
        args = Namespace(
            output_name="vgg-run",
            encoder_type="vgg",
            vit_tune_strategy="na",
            vit_unfreeze_last_n=0,
            decoder_size_tag="custom",
            seed=1,
            lr_decoder=1e-3,
            lr_backbone=1e-3,
        )

        metadata = build_run_metadata(
            args,
            total_params=10,
            trainable_params=8,
            epoch_times=[],
            total_train_time=0.0,
            peak_gpu_memory_mb=0.0,
        )

        self.assertEqual(metadata["mean_epoch_time_sec"], 0.0)
        self.assertEqual(metadata["vit_tune_strategy"], "na")

    def test_parse_args_accepts_study_runtime_flags(self):
        args = parse_args([
            "--lr_decoder", "0.0004",
            "--lr_backbone", "0.00002",
            "--seed", "9",
            "--decoder_size_tag", "small",
        ])

        self.assertEqual(args.lr_decoder, 0.0004)
        self.assertEqual(args.lr_backbone, 0.00002)
        self.assertEqual(args.seed, 9)
        self.assertEqual(args.decoder_size_tag, "small")

    def test_parse_args_uses_study_runtime_defaults(self):
        args = parse_args([])

        self.assertEqual(args.lr_decoder, 1e-3)
        self.assertEqual(args.lr_backbone, 1e-5)
        self.assertEqual(args.seed, 1)
        self.assertEqual(args.decoder_size_tag, "custom")


if __name__ == "__main__":
    unittest.main()
