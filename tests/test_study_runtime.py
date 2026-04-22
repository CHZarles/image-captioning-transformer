import unittest
from argparse import Namespace
import json
import os
import tempfile

import torch

from train import (
    build_optimizer,
    build_run_metadata,
    count_parameters,
    parse_args,
    restore_args_from_checkpoint,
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


class DummyVggStudyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder_proj = torch.nn.Linear(4, 4)
        self.decoder_head = torch.nn.Linear(4, 3)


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

    def test_build_optimizer_omits_empty_backbone_group_for_vgg_model(self):
        model = DummyVggStudyModel()
        args = Namespace(lr_decoder=1e-3, lr_backbone=1e-5)

        optimizer = build_optimizer(model, args)

        self.assertEqual(len(optimizer.param_groups), 1)
        only_group = optimizer.param_groups[0]
        self.assertEqual(only_group["lr"], 1e-3)
        self.assertEqual(
            {id(param) for param in only_group["params"]},
            {id(param) for param in model.parameters()},
        )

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

    def test_parse_args_legacy_lr_sets_decoder_and_backbone_rates(self):
        args = parse_args(["--lr", "0.0007"])

        self.assertEqual(args.lr, 0.0007)
        self.assertEqual(args.lr_decoder, 0.0007)
        self.assertEqual(args.lr_backbone, 0.0007)

    def test_restore_args_from_checkpoint_restores_runtime_fields(self):
        args = Namespace(
            encoder_type="vgg",
            freeze_vit=False,
            vit_model_name="default-vit",
            vit_tune_strategy=None,
            vit_unfreeze_last_n=3,
            embed_dim=256,
            num_layers=4,
            num_heads=8,
            max_len=64,
            seed=1,
            decoder_size_tag="custom",
            lr_decoder=1e-3,
            lr_backbone=1e-5,
        )
        ckpt = {
            "encoder_type": "vit",
            "freeze_vit": False,
            "vit_model_name": "ckpt-vit",
            "vit_tune_strategy": "partial",
            "vit_unfreeze_last_n": 2,
            "embed_dim": 512,
            "num_layers": 6,
            "num_heads": 4,
            "max_len": 32,
            "seed": 9,
            "decoder_size_tag": "large",
            "lr_decoder": 5e-4,
            "lr_backbone": 2e-5,
        }

        restored = restore_args_from_checkpoint(args, ckpt)

        self.assertEqual(restored.seed, 9)
        self.assertEqual(restored.decoder_size_tag, "large")
        self.assertEqual(restored.lr_decoder, 5e-4)
        self.assertEqual(restored.lr_backbone, 2e-5)
        self.assertEqual(restored.vit_tune_strategy, "partial")

    def test_restore_args_from_checkpoint_reads_runtime_fields_from_config(self):
        args = Namespace(
            encoder_type="vgg",
            freeze_vit=False,
            vit_model_name="default-vit",
            vit_tune_strategy=None,
            vit_unfreeze_last_n=3,
            embed_dim=256,
            num_layers=4,
            num_heads=8,
            max_len=64,
            seed=1,
            decoder_size_tag="custom",
            lr_decoder=1e-3,
            lr_backbone=1e-5,
        )
        ckpt = {}

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = os.path.join(tmpdir, "model.pt")
            config_path = os.path.join(tmpdir, "config.json")
            with open(config_path, "w") as config_file:
                json.dump(
                    {
                        "encoder_type": "vit",
                        "freeze_vit": False,
                        "vit_model_name": "config-vit",
                        "vit_tune_strategy": "full",
                        "vit_unfreeze_last_n": 1,
                        "embed_dim": 384,
                        "num_layers": 3,
                        "num_heads": 6,
                        "max_len": 40,
                        "seed": 11,
                        "decoder_size_tag": "small",
                        "lr_decoder": 4e-4,
                        "lr_backbone": 8e-6,
                    },
                    config_file,
                )

            restored = restore_args_from_checkpoint(args, ckpt, checkpoint_path=checkpoint_path)

        self.assertEqual(restored.seed, 11)
        self.assertEqual(restored.decoder_size_tag, "small")
        self.assertEqual(restored.lr_decoder, 4e-4)
        self.assertEqual(restored.lr_backbone, 8e-6)
        self.assertEqual(restored.vit_tune_strategy, "full")


if __name__ == "__main__":
    unittest.main()
