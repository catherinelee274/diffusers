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
Stage 1 training for Unified Latents (UL).

Jointly trains the UL encoder, prior, and decoder.  The objective is:

    L = L_prior + L_decoder

where
    L_prior  = unweighted continuous-time ELBO on the latent prior (w = 1)
    L_decoder = sigmoid-reweighted ELBO on the image decoder

Key design decisions from the paper:
  - The prior MUST use w=1 (unweighted) so that the ELBO is a valid bound.
  - The decoder uses sigmoid reweighting w(λ) = c_lf · sigmoid(b − λ).
  - logsnr_max of the prior equals the encoder's fixed logsnr_0 = 5.

Usage:
    accelerate launch train_ul_stage1.py \\
        --pretrained_model_name_or_path="" \\
        --train_data_dir=/path/to/images \\
        --output_dir=/path/to/checkpoints \\
        --resolution=512 \\
        --train_batch_size=8 \\
        --gradient_accumulation_steps=4 \\
        --learning_rate=1e-4 \\
        --max_train_steps=500000 \\
        --decoder_loss_factor=1.5 \\
        --decoder_sigmoid_bias=3.0
"""

import argparse
import logging
import math
import os
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import diffusers
from diffusers import AutoencoderUL
from diffusers.optimization import get_scheduler
from diffusers.training_utils import compute_snr


logger = get_logger(__name__, log_level="INFO")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 1 UL training: encoder + prior + decoder.")

    parser.add_argument("--train_data_dir", type=str, required=True, help="Path to training image folder.")
    parser.add_argument("--output_dir", type=str, default="ul-stage1-output", help="Output checkpoint directory.")
    parser.add_argument("--resolution", type=int, default=256, help="Training image resolution.")
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lr_scheduler", type=str, default="constant_with_warmup")
    parser.add_argument("--lr_warmup_steps", type=int, default=5000)
    parser.add_argument("--max_train_steps", type=int, default=500_000)
    parser.add_argument("--save_steps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--report_to", type=str, default="tensorboard")

    # UL hyperparameters
    parser.add_argument("--latent_channels", type=int, default=32)
    parser.add_argument("--logsnr_0", type=float, default=5.0, help="Fixed encoder output log-SNR.")
    parser.add_argument(
        "--decoder_loss_factor",
        type=float,
        default=1.5,
        help="c_lf: scales decoder loss.  Controls bitrate. Sweep 1.25–1.7.",
    )
    parser.add_argument(
        "--decoder_sigmoid_bias",
        type=float,
        default=3.0,
        help="b: sigmoid weighting bias. Sweep 2.0–5.0.",
    )

    args = parser.parse_args()
    return args


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class SimpleImageDataset(Dataset):
    """Flat folder of images (jpg/png)."""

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
                transforms.Normalize([0.5], [0.5]),  # → [-1, 1]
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

    # Build model
    model = AutoencoderUL(
        latent_channels=args.latent_channels,
        logsnr_0=args.logsnr_0,
        decoder_loss_factor=args.decoder_loss_factor,
        decoder_sigmoid_bias=args.decoder_sigmoid_bias,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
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
        num_workers=4,
        pin_memory=True,
    )

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * args.gradient_accumulation_steps,
        num_training_steps=args.max_train_steps * args.gradient_accumulation_steps,
    )

    model, optimizer, dataloader, lr_scheduler = accelerator.prepare(model, optimizer, dataloader, lr_scheduler)

    if accelerator.is_main_process:
        accelerator.init_trackers("ul_stage1", config=vars(args))

    global_step = 0
    progress_bar_desc = "Training"

    while global_step < args.max_train_steps:
        model.train()
        for batch in dataloader:
            if global_step >= args.max_train_steps:
                break

            pixel_values = batch["pixel_values"]

            with accelerator.accumulate(model):
                losses = model.compute_loss(pixel_values)
                loss = losses.loss

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1

                # Logging
                if global_step % 100 == 0:
                    logs = {
                        "loss": loss.detach().item(),
                        "prior_loss": losses.prior_loss.detach().item(),
                        "decoder_loss": losses.decoder_loss.detach().item(),
                        # nats → bits per dim estimate from prior loss
                        "bpd_estimate": losses.prior_loss.detach().item() / math.log(2),
                        "lr": lr_scheduler.get_last_lr()[0],
                    }
                    accelerator.log(logs, step=global_step)
                    logger.info(f"Step {global_step}: {logs}")

                # Checkpointing
                if global_step % args.save_steps == 0 and accelerator.is_main_process:
                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    accelerator.save_state(save_path)

                    # Also save the encoder and decoder for stage 2
                    unwrapped = accelerator.unwrap_model(model)
                    unwrapped.encoder.save_pretrained(os.path.join(args.output_dir, "ul-encoder"))
                    unwrapped.decoder.save_pretrained(os.path.join(args.output_dir, "ul-decoder"))
                    unwrapped.save_pretrained(os.path.join(args.output_dir, "autoencoder-ul"))
                    logger.info(f"Saved checkpoint to {save_path}")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(os.path.join(args.output_dir, "autoencoder-ul-final"))
        logger.info("Training complete.")

    accelerator.end_training()


if __name__ == "__main__":
    main()
