"""
Image Captioning: CNN Feature Extraction vs Raw Pixels Comparison
Dataset: Karpathy Flickr8k (pre-extracted VGG features + captions)
         -> Falls back to raw images if VisionEncoderDecoderModel is available

The project compares:
  1. VGG-16 frozen features + Transformer decoder (our main approach)
  2. CNN encoder (ResNet-50/ViT) + Transformer decoder (if models available)

This design works without downloading large image files or Vision models.
"""

import os
import json
import time
import random
import argparse
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import scipy.io as sio
import requests
from io import BytesIO
from PIL import Image
from transformers import ViTModel

from vit_image_cache import ensure_local_image


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
KARPATHY_DIR = "/tmp/flickr8k/flickr8k"
IMAGE_CACHE_DIR = os.path.join(DATA_DIR, "flickr_images")
FLICKR_URL_TEMPLATE = "https://live.staticflickr.com/{server}/{id}_{secret}.jpg"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(IMAGE_CACHE_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Karpathy Flickr8k Dataset
# ---------------------------------------------------------------------------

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

class KarpathyFlickr8k(Dataset):
    """Flickr8k from Karpathy's split with pre-extracted VGG features.

    Expected files in KARPATHY_DIR:
      - dataset.json  : captions + split info (+ image metadata with server/ids)
      - vgg_feats.mat : VGG-16 fc7 features (4096-dim) for all images
    """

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
        super().__init__()
        self.max_len = max_len
        self.image_cache_dir = image_cache_dir
        self.encoder_type = encoder_type
        self.image_transform = image_transform or build_vit_transform(split)
        self.image_loader = image_loader

        # Load captions + splits
        if metadata_override is None:
            with open(os.path.join(karpathy_dir, "dataset.json")) as f:
                data = json.load(f)
        else:
            data = metadata_override

        self.images = data["images"]
        self.split = split

        # Filter by split
        if split == "train":
            self.images = [img for img in self.images if img["split"] in ("train", "restval")]
        else:
            self.images = [img for img in self.images if img["split"] == split]

        # Load VGG features
        if feature_matrix_override is not None:
            self.features = feature_matrix_override
        elif encoder_type == "vgg":
            mat = sio.loadmat(os.path.join(karpathy_dir, "vgg_feats.mat"))
            self.features = mat["feats"].T  # (N, 4096)
        else:
            self.features = None

        # Tokenizer
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        if vocab_bundle is None:
            self._build_vocab()
        else:
            self._set_vocab_bundle(vocab_bundle)

        # Image cache (thread-safe download)
        self._img_cache = {}

    def _build_vocab(self):
        """Build word -> index mapping from all captions."""
        word_counts = {}
        for img in self.images:
            for sent in img["sentences"]:
                for w in sent["tokens"]:
                    word_counts[w] = word_counts.get(w, 0) + 1

        vocab = ["<pad>", "<bos>", "<eos>"] + sorted(word_counts.keys())
        self.word2idx = {w: i for i, w in enumerate(vocab)}
        self.idx2word = {i: w for i, w in enumerate(vocab)}
        self.vocab_size = len(vocab)

    def _set_vocab_bundle(self, vocab_bundle):
        self.word2idx = vocab_bundle["word2idx"]
        self.idx2word = vocab_bundle["idx2word"]
        self.vocab_size = vocab_bundle["vocab_size"]
        self.pad_token_id = vocab_bundle["pad_token_id"]
        self.bos_token_id = vocab_bundle["bos_token_id"]
        self.eos_token_id = vocab_bundle["eos_token_id"]

    def get_vocab_bundle(self):
        return {
            "word2idx": self.word2idx,
            "idx2word": self.idx2word,
            "vocab_size": self.vocab_size,
            "pad_token_id": self.pad_token_id,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
        }

    def encode_caption(self, tokens):
        """Convert tokens to ids with BOS/EOS."""
        ids = [self.bos_token_id]
        for w in tokens:
            if w in self.word2idx:
                ids.append(self.word2idx[w])
        ids.append(self.eos_token_id)
        return ids

    def decode_caption(self, ids):
        """Convert ids back to tokens."""
        words = []
        for i in ids:
            if i == self.eos_token_id:
                break
            if i not in (self.pad_token_id, self.bos_token_id):
                words.append(self.idx2word.get(i, "<unk>"))
        return " ".join(words)

    def __len__(self):
        return len(self.images)

    def get_image(self, idx):
        """Download and return PIL Image from Flickr (cached)."""
        if idx in self._img_cache:
            return self._img_cache[idx]

        img_info = self.images[idx]
        if self.image_loader is not None:
            img = self.image_loader(img_info)
            self._img_cache[idx] = img
            return img

        fname = img_info["filename"]
        photo_id, secret = fname.rsplit(".", 1)[0].split("_")

        cache_path = os.path.join(self.image_cache_dir, fname)
        if os.path.exists(cache_path):
            img = Image.open(cache_path).convert("RGB")
            self._img_cache[idx] = img
            return img

        # Download from Flickr
        for farm in [1, 6, 9]:
            url = f"https://farm{farm}.staticflickr.com/65535/{photo_id}_{secret}.jpg"
            try:
                r = requests.get(url, timeout=15)
                if r.status_code == 200:
                    img = Image.open(BytesIO(r.content)).convert("RGB")
                    img.save(cache_path)
                    self._img_cache[idx] = img
                    return img
            except Exception:
                pass

        # Fallback: create a gray placeholder
        img = Image.new("RGB", (224, 224), color=(128, 128, 128))
        self._img_cache[idx] = img
        return img

    def _load_pil_image(self, img_info):
        if self.image_loader is not None:
            return self.image_loader(img_info)

        cache_path = ensure_local_image(img_info, self.image_cache_dir)
        if cache_path is None:
            return Image.new("RGB", (224, 224), color=(128, 128, 128))
        return Image.open(cache_path).convert("RGB")

    def __getitem__(self, idx):
        img = self.images[idx]
        # Use first caption (can be randomized in training)
        tokens = img["sentences"][0]["tokens"]
        cap_ids = self.encode_caption(tokens)

        # Truncate/pad
        if len(cap_ids) > self.max_len:
            cap_ids = cap_ids[: self.max_len]
        while len(cap_ids) < self.max_len:
            cap_ids.append(self.pad_token_id)

        label = torch.tensor(cap_ids, dtype=torch.long)
        if self.encoder_type == "vit":
            image = self._load_pil_image(img)
            pixel_values = self.image_transform(image)
            return {"pixel_values": pixel_values, "labels": label}

        feat_idx = img["imgid"]
        feat = torch.tensor(self.features[feat_idx], dtype=torch.float32)
        return {"features": feat, "labels": label}


def collate_fn(batch):
    labels = torch.stack([item["labels"] for item in batch])
    # Shift labels for language modeling: input = <bos>...<eos>, target = ...<eos>
    # Decoder input: all except last token
    decoder_input_ids = labels[:, :-1].clone()
    # Labels: all except first token (shift right)
    lm_labels = labels[:, 1:].clone()
    lm_labels[lm_labels == 0] = -100  # ignore pad tokens
    batch_dict = {"decoder_input_ids": decoder_input_ids, "labels": lm_labels}
    if "features" in batch[0]:
        batch_dict["features"] = torch.stack([item["features"] for item in batch])
    else:
        batch_dict["pixel_values"] = torch.stack([item["pixel_values"] for item in batch])
    return batch_dict


# ---------------------------------------------------------------------------
# Model: Feature Encoder + Transformer Decoder
# ---------------------------------------------------------------------------

class FeatureEncoder(torch.nn.Module):
    """Projects VGG features (4096-dim) to transformer hidden dimension."""

    def __init__(self, feat_dim=4096, embed_dim=256):
        super().__init__()
        self.proj = torch.nn.Sequential(
            torch.nn.Linear(feat_dim, embed_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
        )

    def forward(self, features):
        # features: (B, feat_dim)
        # Return: (B, 1, embed_dim) — add sequence dimension for transformer
        x = self.proj(features)
        return x.unsqueeze(1)


def apply_vit_tuning_strategy(vit_backbone, strategy="frozen", unfreeze_last_n=3):
    if unfreeze_last_n < 0:
        raise ValueError("vit_unfreeze_last_n must be >= 0")

    blocks = list(getattr(getattr(vit_backbone, "encoder", None), "layer", []))

    for param in vit_backbone.parameters():
        param.requires_grad = False
    for block in blocks:
        for param in block.parameters():
            param.requires_grad = False

    if strategy == "frozen":
        return

    if strategy == "full":
        for param in vit_backbone.parameters():
            param.requires_grad = True
        return

    if strategy != "partial":
        raise ValueError(f"Unsupported vit_tune_strategy: {strategy}")

    if unfreeze_last_n > len(blocks):
        raise ValueError(
            f"vit_unfreeze_last_n ({unfreeze_last_n}) exceeds available encoder blocks ({len(blocks)})"
        )

    if unfreeze_last_n > 0:
        for block in blocks[-unfreeze_last_n:]:
            for param in block.parameters():
                param.requires_grad = True

    for attr_name in ("layernorm", "post_layernorm"):
        module = getattr(vit_backbone, attr_name, None)
        if module is not None:
            for param in module.parameters():
                param.requires_grad = True


class CaptionTransformer(torch.nn.Module):
    """Feature encoder + Transformer decoder for image captioning.

    Architecture:
      1. FeatureEncoder: (B, 4096) -> (B, 1, embed_dim)
      2. Positional embedding for decoder
      3. Transformer decoder layers
      4. LM head (embed_dim -> vocab_size)
    """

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
        vit_tune_strategy=None,
        vit_unfreeze_last_n=3,
    ):
        super().__init__()
        self.encoder_type = encoder_type
        self.embed_dim = embed_dim
        self.vit_tune_strategy = vit_tune_strategy
        self.vit_unfreeze_last_n = vit_unfreeze_last_n
        if encoder_type == "vgg":
            self.feature_encoder = FeatureEncoder(feat_dim, embed_dim)
            self.vit_backbone = None
            self.visual_projection = None
        elif encoder_type == "vit":
            self.feature_encoder = None
            self.vit_backbone = ViTModel.from_pretrained(vit_model_name)
            strategy = vit_tune_strategy
            if strategy is None:
                strategy = "frozen" if freeze_vit else "full"
            self.vit_tune_strategy = strategy
            apply_vit_tuning_strategy(self.vit_backbone, strategy, vit_unfreeze_last_n)
            self.visual_projection = torch.nn.Linear(
                self.vit_backbone.config.hidden_size,
                embed_dim,
            )
        else:
            raise ValueError(f"Unsupported encoder_type: {encoder_type}")

        # Decoder embeddings
        self.token_embedding = torch.nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_embedding = torch.nn.Parameter(torch.randn(1, 200, embed_dim) * 0.02)

        decoder_layer = torch.nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = torch.nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        self.lm_head = torch.nn.Linear(embed_dim, vocab_size)
        # Tie weights with token embedding
        self.lm_head.weight = self.token_embedding.weight

        self._init_weights()

    def _init_weights(self):
        torch.nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        torch.nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)
        if self.feature_encoder is not None:
            for p in self.feature_encoder.parameters():
                if p.dim() > 1:
                    torch.nn.init.xavier_uniform_(p)
        if self.visual_projection is not None:
            torch.nn.init.xavier_uniform_(self.visual_projection.weight)
            if self.visual_projection.bias is not None:
                torch.nn.init.zeros_(self.visual_projection.bias)
        for p in self.decoder.parameters():
            if p.dim() > 1:
                torch.nn.init.xavier_uniform_(p)
        if self.lm_head.bias is not None:
            torch.nn.init.zeros_(self.lm_head.bias)

    def encode_visual_inputs(self, features=None, pixel_values=None):
        if self.encoder_type == "vgg":
            return self.feature_encoder(features)

        outputs = self.vit_backbone(pixel_values=pixel_values)
        patch_tokens = outputs.last_hidden_state[:, 1:, :]
        return self.visual_projection(patch_tokens)

    def forward(self, features=None, decoder_input_ids=None, pixel_values=None):
        # Encode image features
        memory = self.encode_visual_inputs(features=features, pixel_values=pixel_values)

        # Embed tokens + add positional encoding
        B, T = decoder_input_ids.shape
        x = self.token_embedding(decoder_input_ids)  # (B, T, embed_dim)
        x = x + self.pos_embedding[:, :T, :]         # (B, T, embed_dim)

        # causal mask for decoder
        tgt_mask = torch.nn.Transformer.generate_square_subsequent_mask(T,
            device=x.device)

        # Decode
        output = self.decoder(x, memory, tgt_mask=tgt_mask)  # (B, T, embed_dim)
        logits = self.lm_head(output)                         # (B, T, vocab)
        return logits


@torch.no_grad()
def greedy_decode(
    model,
    features=None,
    tokenizer=None,
    max_len=64,
    bos=1,
    eos=2,
    pixel_values=None,
):
    """Greedy decoding: generate caption given image features."""
    model.eval()
    if features is None and pixel_values is None:
        raise ValueError("greedy_decode requires features or pixel_values")

    visual_inputs = features if features is not None else pixel_values
    device = visual_inputs.device
    B = visual_inputs.size(0)

    # Start with BOS token
    generated = torch.full((B, 1), bos, dtype=torch.long, device=device)

    for _ in range(max_len - 1):
        logits = model(
            features=features,
            decoder_input_ids=generated,
            pixel_values=pixel_values,
        )                                              # (B, T, V)
        next_token_logits = logits[:, -1, :]           # (B, V)
        next_token = next_token_logits.argmax(dim=-1)  # (B,)
        next_token = next_token.unsqueeze(-1)          # (B, 1)
        generated = torch.cat([generated, next_token], dim=1)

        if (next_token == eos).all():
            break

    return generated


def compute_bleu(predictions, references):
    """Compute BLEU-1/2/3/4 scores using NLTK."""
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    scores = {"precisions": [], "bleu": 0.0}
    smooth = SmoothingFunction().method1

    for pred, ref in zip(predictions, references):
        pred_tokens = pred.split()
        ref_tokens = ref.split()

        try:
            # BLEU-1 through BLEU-4
            p1 = sentence_bleu([ref_tokens], pred_tokens, weights=(1, 0, 0, 0), smoothing_function=smooth)
            p2 = sentence_bleu([ref_tokens], pred_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth)
            p3 = sentence_bleu([ref_tokens], pred_tokens, weights=(1/3, 1/3, 1/3, 0), smoothing_function=smooth)
            p4 = sentence_bleu([ref_tokens], pred_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)
        except Exception:
            p1 = p2 = p3 = p4 = 0.0

        scores["precisions"].append((p1, p2, p3, p4))

    # Average over all samples
    n = len(scores["precisions"])
    if n > 0:
        avg = tuple(sum(scores["precisions"][i][j] for i in range(n)) / n for j in range(4))
        scores["precisions"] = list(avg)
        scores["bleu"] = scores["precisions"][3]

    return scores


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def non_negative_int(value):
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model):
    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total_params, trainable_params


def build_optimizer(model, args):
    decoder_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("vit_backbone."):
            backbone_params.append(param)
        else:
            decoder_params.append(param)

    param_groups = []
    if decoder_params:
        param_groups.append({"params": decoder_params, "lr": args.lr_decoder})
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": args.lr_backbone})
    return torch.optim.AdamW(param_groups, weight_decay=0.01)


def build_run_metadata(
    args,
    total_params,
    trainable_params,
    epoch_times,
    total_train_time,
    peak_gpu_memory_mb,
):
    mean_epoch_time_sec = sum(epoch_times) / len(epoch_times) if epoch_times else 0.0
    run_name = getattr(args, "run_name", None) or args.output_name
    return {
        "run_name": run_name,
        "encoder_type": args.encoder_type,
        "vit_tune_strategy": args.vit_tune_strategy,
        "vit_unfreeze_last_n": args.vit_unfreeze_last_n,
        "decoder_size_tag": args.decoder_size_tag,
        "seed": args.seed,
        "lr_decoder": args.lr_decoder,
        "lr_backbone": args.lr_backbone,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "epoch_times_sec": epoch_times,
        "mean_epoch_time_sec": mean_epoch_time_sec,
        "total_train_time_sec": total_train_time,
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
    }

def parse_args(argv=None):
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr_decoder", type=float, default=None)
    parser.add_argument("--lr_backbone", type=float, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--max_len", type=int, default=64)
    parser.add_argument("--output_name", type=str, default=None)
    parser.add_argument(
        "--decoder_size_tag",
        choices=["small", "large", "custom"],
        default="custom",
    )
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--encoder_type", choices=["vgg", "vit"], default="vgg")
    parser.add_argument("--freeze_vit", action="store_true")
    parser.add_argument(
        "--vit_tune_strategy",
        choices=["frozen", "partial", "full"],
        default=None,
    )
    parser.add_argument("--vit_unfreeze_last_n", type=non_negative_int, default=3)
    parser.add_argument(
        "--vit_model_name",
        type=str,
        default="google/vit-base-patch16-224-in21k",
    )
    parser.add_argument("--image_cache_dir", type=str, default=IMAGE_CACHE_DIR)
    args = parser.parse_args(argv)

    legacy_lr_explicit = any(arg == "--lr" or arg.startswith("--lr=") for arg in raw_argv)
    if args.lr_decoder is None:
        args.lr_decoder = args.lr if legacy_lr_explicit else 1e-3
    if args.lr_backbone is None:
        args.lr_backbone = args.lr if legacy_lr_explicit else 1e-5
    return args


def resolve_vit_tune_strategy(args):
    if args.vit_tune_strategy is not None:
        return args.vit_tune_strategy
    if getattr(args, "freeze_vit", False):
        return "frozen"
    return "full" if args.encoder_type == "vit" else "na"

def canonicalize_encoder_metadata(args):
    strategy = resolve_vit_tune_strategy(args)
    args.vit_tune_strategy = strategy
    args.freeze_vit = strategy == "frozen"
    if args.encoder_type == "vgg":
        args.vit_tune_strategy = "na"
        args.freeze_vit = False
        args.vit_unfreeze_last_n = 0
    return args


def restore_args_from_checkpoint(args, ckpt, checkpoint_path=None):
    config_defaults = {}
    if checkpoint_path:
        config_path = os.path.join(os.path.dirname(checkpoint_path), "config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                config_defaults = json.load(f)

    for key in (
        "encoder_type",
        "freeze_vit",
        "vit_model_name",
        "vit_tune_strategy",
        "vit_unfreeze_last_n",
        "embed_dim",
        "num_layers",
        "num_heads",
        "max_len",
        "seed",
        "decoder_size_tag",
        "lr_decoder",
        "lr_backbone",
    ):
        if key in ckpt:
            setattr(args, key, ckpt[key])
        elif key in config_defaults:
            setattr(args, key, config_defaults[key])
    return canonicalize_encoder_metadata(args)


def train(args):
    set_random_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.lr_decoder is None:
        args.lr_decoder = args.lr
    if args.lr_backbone is None:
        args.lr_backbone = args.lr

    # Check Karpathy dataset
    if not os.path.exists(KARPATHY_DIR):
        raise FileNotFoundError(
            f"Karpathy dataset not found at {KARPATHY_DIR}. "
            "Run: python train.py --download_data first"
        )

    ckpt = None
    ckpt_vocab_bundle = None
    # Load checkpoint vocab FIRST if provided (so datasets use correct vocab)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        restore_args_from_checkpoint(args, ckpt, checkpoint_path=args.checkpoint)
        args.vocab_size = ckpt["vocab_size"]
        ckpt_vocab_bundle = {
            "word2idx": ckpt["word2idx"],
            "idx2word": ckpt["idx2word"],
            "vocab_size": ckpt["vocab_size"],
            "pad_token_id": ckpt["pad_token_id"],
            "bos_token_id": ckpt["bos_token_id"],
            "eos_token_id": ckpt["eos_token_id"],
        }
        print(f"Loaded vocab_size={args.vocab_size} from checkpoint")

    canonicalize_encoder_metadata(args)

    run_name = (
        args.output_name
        or f"{args.encoder_type}_transformer_e{args.epochs}_bs{args.batch_size}_lr{args.lr}"
    )
    args.run_name = run_name
    run_dir = os.path.join(OUTPUT_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)

    # Save config after checkpoint metadata is resolved.
    config = vars(args).copy()
    config["device"] = str(device)
    config["run_dir"] = run_dir
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"Device: {device}")
    print(f"Loading Karpathy Flickr8k dataset from {KARPATHY_DIR}")

    train_ds = KarpathyFlickr8k(
        split="train",
        max_len=args.max_len,
        vocab_bundle=ckpt_vocab_bundle,
        encoder_type=args.encoder_type,
        image_cache_dir=args.image_cache_dir,
    )
    shared_vocab_bundle = train_ds.get_vocab_bundle()
    val_ds = KarpathyFlickr8k(
        split="val",
        max_len=args.max_len,
        vocab_bundle=shared_vocab_bundle,
        encoder_type=args.encoder_type,
        image_cache_dir=args.image_cache_dir,
    )
    test_ds = KarpathyFlickr8k(
        split="test",
        max_len=args.max_len,
        vocab_bundle=shared_vocab_bundle,
        encoder_type=args.encoder_type,
        image_cache_dir=args.image_cache_dir,
    )

    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    print(f"  Vocab size: {train_ds.vocab_size}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                               shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                             collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                              collate_fn=collate_fn, num_workers=0)

    # Build model
    model = CaptionTransformer(
        vocab_size=train_ds.vocab_size,
        embed_dim=args.embed_dim,
        nhead=args.num_heads,
        num_layers=args.num_layers,
        feat_dim=4096,  # VGG fc7 features
        encoder_type=args.encoder_type,
        vit_model_name=args.vit_model_name,
        freeze_vit=args.freeze_vit,
        vit_tune_strategy=args.vit_tune_strategy,
        vit_unfreeze_last_n=args.vit_unfreeze_last_n,
    ).to(device)

    total_params, trainable_params = count_parameters(model)
    print(f"  Total params: {total_params:,} | Trainable: {trainable_params:,}")

    optimizer = build_optimizer(model, args)
    total_steps = len(train_loader) * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    cross_entropy = torch.nn.CrossEntropyLoss(ignore_index=-100)

    train_start = time.time()
    best_bleu = 0
    epoch_times = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    if not args.eval_only:
        train_losses = []
        val_bleu_scores = []

        for epoch in range(1, args.epochs + 1):
            epoch_start = time.time()
            model.train()
            epoch_loss = 0
            steps = 0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
            for batch in pbar:
                decoder_input = batch["decoder_input_ids"].to(device)
                labels = batch["labels"].to(device)
                if args.encoder_type == "vgg":
                    logits = model(
                        features=batch["features"].to(device),
                        decoder_input_ids=decoder_input,
                    )
                else:
                    logits = model(
                        pixel_values=batch["pixel_values"].to(device),
                        decoder_input_ids=decoder_input,
                    )
                loss = cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                epoch_loss += loss.item()
                steps += 1
                pbar.set_postfix({"loss": f"{epoch_loss/steps:.4f}"})

            train_losses.append(epoch_loss / steps)

            # Evaluate on validation set
            model.eval()
            preds = []
            refs = []
            for batch in tqdm(val_loader, desc="Evaluating"):
                labels = batch["labels"]  # (B, T+1)

                with torch.no_grad():
                    if args.encoder_type == "vgg":
                        gen = greedy_decode(
                            model,
                            features=batch["features"].to(device),
                            tokenizer=train_ds,
                            max_len=args.max_len,
                            bos=1,
                            eos=2,
                        )
                    else:
                        gen = greedy_decode(
                            model,
                            tokenizer=train_ds,
                            max_len=args.max_len,
                            bos=1,
                            eos=2,
                            pixel_values=batch["pixel_values"].to(device),
                        )

                for i in range(gen.size(0)):
                    pred = val_ds.decode_caption(gen[i].cpu().tolist())
                    ref = val_ds.decode_caption(labels[i].tolist())
                    preds.append(pred)
                    refs.append(ref)

            bleu_scores = compute_bleu(preds, refs)
            val_bleu = bleu_scores["bleu"] * 100
            val_bleu_scores.append(val_bleu)

            epoch_time = time.time() - epoch_start
            epoch_times.append(epoch_time)
            elapsed = time.time() - train_start

            print(f"\nEpoch {epoch}/{args.epochs} | "
                  f"Loss: {train_losses[-1]:.4f} | "
                  f"Val BLEU-1/2/3/4: "
                  f"{bleu_scores['precisions'][0]*100:.1f} / "
                  f"{bleu_scores['precisions'][1]*100:.1f} / "
                  f"{bleu_scores['precisions'][2]*100:.1f} / "
                  f"{val_bleu:.2f} | "
                  f"Time: {epoch_time/60:.1f}min | "
                  f"Elapsed: {elapsed/3600:.1f}h")

            if val_bleu > best_bleu:
                best_bleu = val_bleu
                checkpoint = {
                    "model_state": model.state_dict(),
                    "encoder_type": args.encoder_type,
                    "freeze_vit": args.freeze_vit,
                    "vit_tune_strategy": args.vit_tune_strategy,
                    "vit_unfreeze_last_n": args.vit_unfreeze_last_n,
                    "vit_model_name": args.vit_model_name,
                    "embed_dim": args.embed_dim,
                    "num_layers": args.num_layers,
                    "num_heads": args.num_heads,
                    "max_len": args.max_len,
                    "vocab_size": train_ds.vocab_size,
                    "word2idx": train_ds.word2idx,
                    "idx2word": train_ds.idx2word,
                    "pad_token_id": train_ds.pad_token_id,
                    "bos_token_id": train_ds.bos_token_id,
                    "eos_token_id": train_ds.eos_token_id,
                }
                torch.save(checkpoint, os.path.join(run_dir, "best_model.pt"))
                print(f"  -> Saved best model (BLEU={val_bleu:.2f})")

        # Save training curves
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(range(1, len(train_losses)+1), train_losses, "b-o")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Training Loss")
        axes[0].set_title("Training Loss Curve")
        axes[0].grid(True)

        axes[1].plot(range(1, len(val_bleu_scores)+1), val_bleu_scores, "r-o")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Val BLEU-4 (%)")
        axes[1].set_title("Validation BLEU-4")
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, "training_curve.png"), dpi=150)
        plt.close()
        print(f"Training curves saved to {run_dir}")

    # Load checkpoint
    if args.checkpoint:
        model.load_state_dict(ckpt["model_state"])

    # Test evaluation
    model.eval()
    preds = []
    refs = []
    all_gen_ids = []

    for batch in tqdm(test_loader, desc="Test Evaluation"):
        labels = batch["labels"]

        with torch.no_grad():
            if args.encoder_type == "vgg":
                gen = greedy_decode(
                    model,
                    features=batch["features"].to(device),
                    tokenizer=train_ds,
                    max_len=args.max_len,
                    bos=1,
                    eos=2,
                )
            else:
                gen = greedy_decode(
                    model,
                    tokenizer=train_ds,
                    max_len=args.max_len,
                    bos=1,
                    eos=2,
                    pixel_values=batch["pixel_values"].to(device),
                )

        for i in range(gen.size(0)):
            pred = test_ds.decode_caption(gen[i].cpu().tolist())
            ref = test_ds.decode_caption(labels[i].tolist())
            preds.append(pred)
            refs.append(ref)
            all_gen_ids.append(gen[i].cpu().tolist())

    bleu_scores = compute_bleu(preds, refs)
    print(f"\n=== Test Results ===")
    print(f"Test BLEU-1: {bleu_scores['precisions'][0]*100:.2f}%")
    print(f"Test BLEU-2: {bleu_scores['precisions'][1]*100:.2f}%")
    print(f"Test BLEU-3: {bleu_scores['precisions'][2]*100:.2f}%")
    print(f"Test BLEU-4: {bleu_scores['bleu']*100:.2f}%")

    results = {
        "encoder": (
            "vgg16-fc7-frozen"
            if args.encoder_type == "vgg"
            else f"{args.vit_model_name}-patch-tokens"
        ),
        "run_name": args.run_name,
        "encoder_type": args.encoder_type,
        "vit_tune_strategy": args.vit_tune_strategy,
        "decoder_size_tag": args.decoder_size_tag,
        "seed": args.seed,
        "bleu1": bleu_scores["precisions"][0] * 100,
        "bleu2": bleu_scores["precisions"][1] * 100,
        "bleu3": bleu_scores["precisions"][2] * 100,
        "bleu4": bleu_scores["bleu"] * 100,
    }
    with open(os.path.join(run_dir, "test_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Generate sample captions with real images
    print("\n=== Sample Captions ===")
    indices = np.random.choice(len(test_ds), min(8, len(test_ds)), replace=False)
    fig, axes = plt.subplots(2, 4, figsize=(16, 10))
    axes = axes.flatten()

    for i, idx in enumerate(indices):
        sample = test_ds[idx]
        with torch.no_grad():
            if args.encoder_type == "vgg":
                gen_ids = greedy_decode(
                    model,
                    features=sample["features"].unsqueeze(0).to(device),
                    tokenizer=train_ds,
                    max_len=args.max_len,
                )
            else:
                gen_ids = greedy_decode(
                    model,
                    tokenizer=train_ds,
                    max_len=args.max_len,
                    pixel_values=sample["pixel_values"].unsqueeze(0).to(device),
                )
        pred = test_ds.decode_caption(gen_ids[0].cpu().tolist())
        ref = test_ds.decode_caption(sample["labels"].tolist())

        # Load real image from Flickr
        img = test_ds.get_image(idx)

        axes[i].imshow(img)
        axes[i].axis("off")
        axes[i].set_title(f"Pred: {pred[:50]}\nRef: {ref[:50]}",
                          fontsize=7, wrap=True)

    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "sample_captions.png"), dpi=150)
    plt.close()

    with open(os.path.join(run_dir, "sample_captions.txt"), "w") as f:
        for i, idx in enumerate(indices):
            sample = test_ds[idx]
            with torch.no_grad():
                if args.encoder_type == "vgg":
                    gen_ids = greedy_decode(
                        model,
                        features=sample["features"].unsqueeze(0).to(device),
                        tokenizer=train_ds,
                        max_len=args.max_len,
                    )
                else:
                    gen_ids = greedy_decode(
                        model,
                        tokenizer=train_ds,
                        max_len=args.max_len,
                        pixel_values=sample["pixel_values"].unsqueeze(0).to(device),
                    )
            pred = test_ds.decode_caption(gen_ids[0].cpu().tolist())
            ref = test_ds.decode_caption(sample["labels"].tolist())
            f.write(f"[Sample {i+1}]\nPrediction: {pred}\nReference:   {ref}\n\n")

    peak_gpu_memory_mb = 0.0
    if torch.cuda.is_available():
        peak_gpu_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    total_time = time.time() - train_start
    run_metadata = build_run_metadata(
        args,
        total_params=total_params,
        trainable_params=trainable_params,
        epoch_times=epoch_times,
        total_train_time=total_time,
        peak_gpu_memory_mb=peak_gpu_memory_mb,
    )
    with open(os.path.join(run_dir, "run_metadata.json"), "w") as f:
        json.dump(run_metadata, f, indent=2)

    print(f"\n=== Done! Results in {run_dir} ===")
    print(f"Total time: {total_time/3600:.1f}h")
    return results


if __name__ == "__main__":
    args = parse_args()
    train(args)
