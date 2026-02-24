#!/usr/bin/env python3
# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Stage 2 training for Unified Latents (UL).

Trains a larger base model on *frozen* z_clean latents produced by the Stage 1
encoder.  This is equivalent to standard latent diffusion model training, but
with the following critical differences from a vanilla LDM:

1. **logsnr_max is fixed** to the encoder's ``logsnr_0 = 5``.  The prior cannot
   see noise levels above this — doing so would be out-of-distribution.

2. **Prediction target is z_clean** (i.e. x-prediction, not ε-prediction).
   The paper (§3.3) explicitly states this; ε-prediction is numerically less
   stable in the high-SNR regime near t=0.

3. **Sigmoid reweighting** is used (unlike Stage 1's prior which uses w=1).
   The Stage 2 base model uses ``w(λ) = sigmoid(λ - b)`` to focus on
   medium-to-high SNR levels, matching the decoder's training distribution.

Because the encoder is frozen, Stage 2 can use much larger batch sizes (no
decoder forward pass) and can be trained on pre-cached latent shards for speed.

Usage:
    accelerate launch train_ul_stage2.py \\
        --encoder_path=/path/to/ul-encoder \\
        --train_data_dir=/path/to/images \\
        --output_dir=/path/to/stage2-output \\
        --resolution=512 \\
        --train_batch_size=32 \\
        --learning_rate=1e-4 \\
        --max_train_steps=1000000
"""

import argparse
import logging
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from diffusers import AutoencoderUL
from diffusers.models.autoencoders.autoencoder_ul import (
    _ULPrior,
    _alpha_sigma_from_logsnr,
    _broadcast,
    _logsnr_linear,
)
from diffusers.optimization import get_scheduler


logger = get_logger(__name__, log_level="INFO")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 2 UL training: base model on frozen latents.")

    parser.add_argument(
        "--encoder_path",
        type=str,
        required=True,
        help="Path to the frozen Stage 1 AutoencoderUL (or just its encoder).",
    )
    parser.add_argument("--train_data_dir", type=str, required=True, help="Path to training image folder.")
    parser.add_argument("--output_dir", type=str, default="ul-stage2-output")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--train_batch_size", type=int, default=32)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lr_scheduler", type=str, default="constant_with_warmup")
    parser.add_argument("--lr_warmup_steps", type=int, default=5000)
    parser.add_argument("--max_train_steps", type=int, default=1_000_000)
    parser.add_argument("--save_steps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--report_to", type=str, default="tensorboard")

    # Base model architecture (paper: 2-level ViT, [512, 1024] channels, [6, 16] blocks)
    parser.add_argument("--base_hidden_dim", type=int, default=1024)
    parser.add_argument("--base_num_layers", type=int, default=22, help="Total transformer layers in the base model.")
    parser.add_argument("--base_num_heads", type=int, default=16)
    parser.add_argument("--base_dropout", type=float, default=0.1)

    # UL schedule params (must match Stage 1)
    parser.add_argument("--latent_channels", type=int, default=32)
    parser.add_argument("--logsnr_0", type=float, default=5.0)
    parser.add_argument("--latent_logsnr_min", type=float, default=-10.0)
    parser.add_argument(
        "--sigmoid_bias",
        type=float,
        default=3.0,
        help="b in sigmoid reweighting w(λ) = sigmoid(λ − b).",
    )

    args = parser.parse_args()
    return args


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class SimpleImageDataset(Dataset):
    EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

    def __init__(self, root: str, resolution: int):
        self.paths = [p for p in Path(root).rglob("*") if p.suffix.lower() in self.EXTENSIONS]
        if not self.paths:
            raise ValueError(f"No images found in {root}")
        self.transform = transforms.Compose(
            [
                transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(resolution),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        from PIL import Image

        img = Image.open(self.paths[idx]).convert("RGB")
        return {"pixel_values": self.transform(img)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=ProjectConfiguration(project_dir=args.output_dir, logging_dir=args.output_dir),
    )

    if args.seed is not None:
        set_seed(args.seed)

    # Load frozen Stage 1 autoencoder for encoding only
    stage1_vae = AutoencoderUL.from_pretrained(args.encoder_path)
    stage1_vae.requires_grad_(False)
    stage1_vae.eval()

    # Build Stage 2 base model (larger ViT, same architecture as the prior but bigger)
    # The paper uses a 2-level ViT [512, 1024] channels; here we use _ULPrior with
    # larger hidden_dim as a single-level approximation.  For a true 2-level ViT,
    # replace this with a custom multi-scale transformer.
    base_model = _ULPrior(
        latent_channels=args.latent_channels,
        hidden_dim=args.base_hidden_dim,
        num_layers=args.base_num_layers,
        num_heads=args.base_num_heads,
        dropout=args.base_dropout,
    )

    logger.info(
        f"Stage 1 encoder params: {sum(p.numel() for p in stage1_vae.encoder.parameters()) / 1e6:.1f}M  (frozen)"
    )
    logger.info(
        f"Stage 2 base model params: {sum(p.numel() for p in base_model.parameters()) / 1e6:.1f}M"
    )

    optimizer = torch.optim.AdamW(
        base_model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
        eps=1e-8,
    )

    dataset = SimpleImageDataset(args.train_data_dir, args.resolution)
    dataloader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
    )

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * args.gradient_accumulation_steps,
        num_training_steps=args.max_train_steps * args.gradient_accumulation_steps,
    )

    stage1_vae, base_model, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        stage1_vae, base_model, optimizer, dataloader, lr_scheduler
    )

    if accelerator.is_main_process:
        accelerator.init_trackers("ul_stage2", config=vars(args))

    logsnr_0 = args.logsnr_0
    logsnr_min = args.latent_logsnr_min

    global_step = 0

    while global_step < args.max_train_steps:
        base_model.train()

        for batch in dataloader:
            if global_step >= args.max_train_steps:
                break

            pixel_values = batch["pixel_values"]
            B = pixel_values.shape[0]
            device = pixel_values.device
            dtype = pixel_values.dtype

            # Encode images to z_clean with frozen Stage 1 encoder (no grad)
            with torch.no_grad():
                enc = stage1_vae.encode(pixel_values)
                z_clean = enc.z_clean  # (B, C, H, W)

            # Sample random t in [0, 1] for diffusion training
            t = torch.rand(B, device=device, dtype=dtype)

            # Noise schedule: linear log-SNR from logsnr_0 (t=0) to logsnr_min (t=1)
            # CRITICAL: logsnr_max must equal the encoder's logsnr_0
            lam_t = _logsnr_linear(t, logsnr_0, logsnr_min)
            alpha_t, sigma_t = _alpha_sigma_from_logsnr(lam_t)

            eps = torch.randn_like(z_clean)
            z_t = _broadcast(alpha_t, z_clean.ndim) * z_clean + _broadcast(sigma_t, z_clean.ndim) * eps

            with accelerator.accumulate(base_model):
                # Predict z_clean (x-prediction, not ε-prediction — see §3.3)
                z_pred = base_model(z_t, t)

                # Sigmoid reweighting w(λ) = sigmoid(λ − b)
                # Unlike Stage 1 prior (w=1), Stage 2 base model uses sigmoid weighting.
                w = torch.sigmoid(lam_t - args.sigmoid_bias)

                mse = (z_clean - z_pred).pow(2).flatten(1).mean(1)  # (B,)
                loss = (w * mse).mean()

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(base_model.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1

                if global_step % 100 == 0:
                    logs = {
                        "loss": loss.detach().item(),
                        "lr": lr_scheduler.get_last_lr()[0],
                    }
                    accelerator.log(logs, step=global_step)
                    logger.info(f"Step {global_step}: {logs}")

                if global_step % args.save_steps == 0 and accelerator.is_main_process:
                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    accelerator.save_state(save_path)
                    logger.info(f"Saved checkpoint to {save_path}")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(base_model)
        torch.save(unwrapped.state_dict(), os.path.join(args.output_dir, "base_model_final.pt"))
        logger.info("Stage 2 training complete.")

    accelerator.end_training()


if __name__ == "__main__":
    main()
