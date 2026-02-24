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
Unified Latents (UL) autoencoder.

Reference: "Unified Latents (UL): How to Train Your Latents" (arXiv:2602.17270)
  Heek, Hoogeboom, Mensink, Salimans.

The key idea: encode images into deterministic latents z_clean, then jointly train
  - a diffusion *prior* over z_clean (with unweighted ELBO, w=1)
  - a diffusion *decoder* in image space conditioned on noised latents z_0

The encoder forward-noises z_clean to a fixed logsnr_0=5 to produce z_0, which
links the encoder's noise level to the prior's minimum noise level.

Stage 1: train encoder + prior + decoder jointly.
Stage 2: freeze encoder/decoder, train a larger base model on z_clean latents.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...configuration_utils import ConfigMixin, register_to_config
from ...utils import BaseOutput
from ...utils.accelerate_utils import apply_forward_hook
from ...utils.torch_utils import randn_tensor
from ..attention_processor import Attention
from ..embeddings import get_timestep_embedding
from ..modeling_utils import ModelMixin
from .vae import DecoderOutput, Encoder


# ---------------------------------------------------------------------------
# Output dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ULEncoderOutput(BaseOutput):
    """Output of the UL encoder.

    Args:
        z_clean (`torch.Tensor`): Deterministic latent representation.
        z_0 (`torch.Tensor`): z_clean forward-noised to logsnr_0.
    """

    z_clean: torch.Tensor
    z_0: torch.Tensor


@dataclass
class ULAutoencoderOutput(BaseOutput):
    """Output of :class:`AutoencoderUL` during training.

    Args:
        loss (`torch.Tensor`): Total training loss (prior + decoder).
        prior_loss (`torch.Tensor`): Diffusion prior loss (unweighted ELBO).
        decoder_loss (`torch.Tensor`): Diffusion decoder loss (sigmoid-reweighted ELBO).
    """

    loss: torch.Tensor
    prior_loss: torch.Tensor
    decoder_loss: torch.Tensor


# ---------------------------------------------------------------------------
# Noise schedule helpers
# ---------------------------------------------------------------------------


def _logsnr_linear(t: torch.Tensor, logsnr_max: float, logsnr_min: float) -> torch.Tensor:
    """Linear interpolation between logsnr_max (t=0) and logsnr_min (t=1)."""
    return logsnr_max + t * (logsnr_min - logsnr_max)


def _alpha_sigma_from_logsnr(logsnr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (alpha, sigma) for a given log-SNR tensor."""
    alpha = torch.sqrt(torch.sigmoid(logsnr))
    sigma = torch.sqrt(torch.sigmoid(-logsnr))
    return alpha, sigma


def _broadcast(t: torch.Tensor, ndim: int) -> torch.Tensor:
    """Reshape 1-D batch tensor to (B, 1, 1, ...) for broadcasting over spatial dims."""
    return t.view(-1, *([1] * (ndim - 1)))


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class _ResBlock(nn.Module):
    """Basic ResNet block with GroupNorm + SiLU, no time conditioning."""

    def __init__(self, channels: int, groups: int = 32):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, channels, eps=1e-6)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels, eps=1e-6)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class _DownBlock(nn.Module):
    """ResBlocks followed by 2× stride-2 conv downsampling."""

    def __init__(self, in_ch: int, out_ch: int, num_res_blocks: int, groups: int = 32):
        super().__init__()
        self.in_conv = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.res_blocks = nn.Sequential(*[_ResBlock(out_ch, groups) for _ in range(num_res_blocks)])
        self.downsample = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_conv(x)
        x = self.res_blocks(x)
        return self.downsample(x)


class _UpBlock(nn.Module):
    """2× nearest-neighbour upsample followed by ResBlocks."""

    def __init__(self, in_ch: int, out_ch: int, num_res_blocks: int, groups: int = 32):
        super().__init__()
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
        )
        self.res_blocks = nn.Sequential(*[_ResBlock(out_ch, groups) for _ in range(num_res_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res_blocks(self.upsample(x))


# ---------------------------------------------------------------------------
# Time-conditioned ResNet block (used in UVit decoder)
# ---------------------------------------------------------------------------


class _ResBlockTime(nn.Module):
    """ResNet block with additive time-step conditioning."""

    def __init__(self, channels: int, temb_dim: int, groups: int = 32):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, channels, eps=1e-6)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.temb_proj = nn.Linear(temb_dim, channels)
        self.norm2 = nn.GroupNorm(groups, channels, eps=1e-6)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


# ---------------------------------------------------------------------------
# Attention block (for ViT prior and UVit decoder)
# ---------------------------------------------------------------------------


class _AttentionBlock(nn.Module):
    """Self-attention block with pre-norm LayerNorm."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h, _ = self.attn(h, h, h)
        return x + self.dropout(h)


class _CrossAttentionBlock(nn.Module):
    """Cross-attention block: query from x, key/value from context."""

    def __init__(self, dim: int, context_dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.norm_x = nn.LayerNorm(dim)
        self.norm_ctx = nn.LayerNorm(context_dim)
        self.kv_proj = nn.Linear(context_dim, 2 * dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q = self.norm_x(x)
        ctx = self.norm_ctx(context)
        kv = self.kv_proj(ctx)
        k, v = kv.chunk(2, dim=-1)
        h, _ = self.attn(q, k, v)
        return x + self.dropout(h)


class _FeedForward(nn.Module):
    """Two-layer FFN with GELU, used in transformer blocks."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class _TransformerBlock(nn.Module):
    """Standard transformer block: self-attn + FFN."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.attn = _AttentionBlock(dim, num_heads, dropout)
        self.ff = _FeedForward(dim, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(self.attn(x))


class _CrossTransformerBlock(nn.Module):
    """Transformer block with self-attn + cross-attn + FFN."""

    def __init__(
        self,
        dim: int,
        context_dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.self_attn = _AttentionBlock(dim, num_heads, dropout)
        self.cross_attn = _CrossAttentionBlock(dim, context_dim, num_heads, dropout)
        self.ff = _FeedForward(dim, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = self.self_attn(x)
        x = self.cross_attn(x, context)
        return self.ff(x)


# ---------------------------------------------------------------------------
# ResNet Encoder (image → z_clean)
# ---------------------------------------------------------------------------


class _ResNetEncoder(nn.Module):
    """
    Hierarchical ResNet encoder that maps images to deterministic latents.

    Architecture (from paper Section 5.1):
      channels = [128, 256, 512, 512], 2 res-blocks per downsample, 3 in final.
      Produces 16× spatial downsampling (4 strided convolutions).
    """

    def __init__(
        self,
        in_channels: int = 3,
        latent_channels: int = 32,
        block_out_channels: Tuple[int, ...] = (128, 256, 512, 512),
        num_res_blocks: int = 2,
        norm_groups: int = 32,
    ):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, block_out_channels[0], 3, padding=1)

        self.down_blocks = nn.ModuleList()
        ch = block_out_channels[0]
        for i, out_ch in enumerate(block_out_channels):
            # Extra res block in the final stage (paper: 3 blocks)
            n = (num_res_blocks + 1) if (i == len(block_out_channels) - 1) else num_res_blocks
            self.down_blocks.append(_DownBlock(ch, out_ch, n, norm_groups))
            ch = out_ch

        # Mid block (no downsampling)
        self.mid_block = nn.Sequential(
            _ResBlock(ch, norm_groups),
            _AttentionBlock(ch, num_heads=ch // 64),
            _ResBlock(ch, norm_groups),
        )

        self.norm_out = nn.GroupNorm(norm_groups, ch, eps=1e-6)
        self.conv_out = nn.Conv2d(ch, latent_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        for block in self.down_blocks:
            x = block(x)
        # mid_block contains mixed Conv2d and MultiheadAttention; handle manually
        res1, attn, res2 = self.mid_block[0], self.mid_block[1], self.mid_block[2]
        x = res1(x)
        B, C, H, W = x.shape
        tokens = x.reshape(B, C, H * W).permute(0, 2, 1)  # (B, H*W, C)
        tokens = attn(tokens)
        x = tokens.permute(0, 2, 1).reshape(B, C, H, W)
        x = res2(x)
        return self.conv_out(F.silu(self.norm_out(x)))


# ---------------------------------------------------------------------------
# UL Prior: Single-level ViT over latent patches
# ---------------------------------------------------------------------------


class _ULPrior(nn.Module):
    """
    Diffusion prior operating on latent space tokens.

    Predicts z_clean given noised z_t and continuous timestep t.
    Architecture: single-level ViT, 8 transformer blocks, 1024 channels (paper §5.1).
    Uses *unweighted* ELBO (w=1) — critical for a valid bound.
    """

    def __init__(
        self,
        latent_channels: int = 32,
        hidden_dim: int = 1024,
        num_layers: int = 8,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        patch_size: int = 1,
    ):
        super().__init__()
        self.patch_size = patch_size
        token_dim = latent_channels * patch_size * patch_size

        # Input projection: latent tokens → hidden_dim
        self.token_proj = nn.Linear(token_dim, hidden_dim)

        # Timestep embedding
        self.temb_dim = hidden_dim
        self.temb_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

        self.blocks = nn.ModuleList(
            [_TransformerBlock(hidden_dim, num_heads, mlp_ratio, dropout) for _ in range(num_layers)]
        )

        self.norm_out = nn.LayerNorm(hidden_dim)
        self.proj_out = nn.Linear(hidden_dim, token_dim)

    def _get_temb(self, t: torch.Tensor) -> torch.Tensor:
        sincos = get_timestep_embedding(t, self.temb_dim, flip_sin_to_cos=True, downscale_freq_shift=0)
        return self.temb_proj(sincos)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_t: Noised latent ``(B, C, H, W)``.
            t:   Continuous timestep in [0, 1], shape ``(B,)``.

        Returns:
            Predicted z_clean of shape ``(B, C, H, W)``.
        """
        B, C, H, W = z_t.shape
        p = self.patch_size

        # Patchify: (B, C, H, W) → (B, (H/p)*(W/p), C*p*p)
        Hp, Wp = H // p, W // p
        tokens = z_t.reshape(B, C, Hp, p, Wp, p).permute(0, 2, 4, 1, 3, 5)
        tokens = tokens.reshape(B, Hp * Wp, C * p * p)
        tokens = self.token_proj(tokens)

        # Add timestep embedding
        temb = self._get_temb(t)  # (B, D)
        tokens = tokens + temb.unsqueeze(1)

        for block in self.blocks:
            tokens = block(tokens)

        tokens = self.proj_out(self.norm_out(tokens))  # (B, Hp*Wp, C*p*p)

        # Unpatchify
        tokens = tokens.reshape(B, Hp, Wp, C, p, p).permute(0, 3, 1, 4, 2, 5)
        return tokens.reshape(B, C, H, W)


# ---------------------------------------------------------------------------
# UL Decoder: UVit in image space conditioned on z_0
# ---------------------------------------------------------------------------


class _ULDecoder(nn.Module):
    """
    Diffusion decoder in image space conditioned on noised latent z_0.

    Hybrid conv-transformer (UVit) architecture:
      - Conv encoder path: [128, 256, 512] channels, 2 res-blocks + downsample
      - Transformer bottleneck: 8 blocks × 1024 channels, dropout 0.1
      - Conv decoder path: symmetric upsample blocks

    The latent z_0 is projected to context tokens and injected via cross-attention
    at every transformer block.

    Uses sigmoid-reweighted ELBO: w(λ) = loss_factor × sigmoid(sigmoid_bias − λ).
    """

    def __init__(
        self,
        out_channels: int = 3,
        latent_channels: int = 32,
        conv_channels: Tuple[int, ...] = (128, 256, 512),
        transformer_dim: int = 1024,
        num_transformer_layers: int = 8,
        num_heads: int = 16,
        dropout: float = 0.1,
        norm_groups: int = 32,
    ):
        super().__init__()
        self.out_channels = out_channels
        temb_dim = transformer_dim

        # Timestep embedding
        self.temb_proj = nn.Sequential(
            nn.Linear(transformer_dim, transformer_dim * 4),
            nn.SiLU(),
            nn.Linear(transformer_dim * 4, temb_dim),
        )

        # Latent context projection (z_0 → context tokens for cross-attention)
        self.ctx_proj = nn.Linear(latent_channels, transformer_dim)

        # Input projection (noised image x_t → conv features)
        self.conv_in = nn.Conv2d(out_channels, conv_channels[0], 3, padding=1)

        # Encoder path
        self.enc_blocks = nn.ModuleList()
        ch = conv_channels[0]
        for out_ch in conv_channels[1:]:
            self.enc_blocks.append(_DownBlock(ch, out_ch, num_res_blocks=2, groups=norm_groups))
            ch = out_ch

        # Bridge conv → transformer dim
        self.to_transformer = nn.Conv2d(ch, transformer_dim, 1)
        self.from_transformer = nn.Conv2d(transformer_dim, ch, 1)

        # Transformer bottleneck with cross-attention on z_0
        self.transformer_blocks = nn.ModuleList(
            [
                _CrossTransformerBlock(transformer_dim, transformer_dim, num_heads, dropout=dropout)
                for _ in range(num_transformer_layers)
            ]
        )

        # Decoder path (symmetric)
        self.dec_blocks = nn.ModuleList()
        rev_channels = list(reversed(conv_channels))
        for i, out_ch in enumerate(rev_channels[1:]):
            skip_ch = rev_channels[i]
            self.dec_blocks.append(_UpBlock(skip_ch, out_ch, num_res_blocks=2, groups=norm_groups))
        ch = rev_channels[-1]

        self.norm_out = nn.GroupNorm(norm_groups, ch, eps=1e-6)
        self.conv_out = nn.Conv2d(ch, out_channels, 3, padding=1)

    def _get_temb(self, t: torch.Tensor, dim: int) -> torch.Tensor:
        sincos = get_timestep_embedding(t, dim, flip_sin_to_cos=True, downscale_freq_shift=0)
        return self.temb_proj(sincos)

    def forward(self, x_t: torch.Tensor, z_0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_t: Noised image  ``(B, C_img, H, W)``.
            z_0: Noised latent ``(B, C_lat, Hl, Wl)``.
            t:   Continuous timestep in [0, 1], shape ``(B,)``.

        Returns:
            Predicted clean image x_pred ``(B, C_img, H, W)``.
        """
        B, C, H, W = x_t.shape

        # Build latent context tokens from z_0
        Bl, Cl, Hl, Wl = z_0.shape
        ctx_tokens = z_0.reshape(Bl, Cl, Hl * Wl).permute(0, 2, 1)  # (B, Hl*Wl, Cl)
        ctx_tokens = self.ctx_proj(ctx_tokens)  # (B, Hl*Wl, D)

        # Timestep embedding (broadcast to add at each transformer block below)
        temb = self._get_temb(t, self.temb_proj[0].in_features)  # (B, D)
        ctx_tokens = ctx_tokens + temb.unsqueeze(1)

        # Conv encoder
        x = self.conv_in(x_t)
        skips = [x]
        for block in self.enc_blocks:
            x = block(x)
            skips.append(x)

        # Conv → token
        Bx, Cx, Hx, Wx = x.shape
        x = self.to_transformer(x)
        tokens = x.reshape(Bx, self.to_transformer.out_channels, Hx * Wx).permute(0, 2, 1)

        # Transformer bottleneck
        for block in self.transformer_blocks:
            tokens = block(tokens, ctx_tokens)

        # Token → conv
        x = tokens.permute(0, 2, 1).reshape(Bx, self.from_transformer.in_channels, Hx, Wx)
        x = self.from_transformer(x)

        # Conv decoder (with skip connections)
        for i, block in enumerate(self.dec_blocks):
            skip = skips[-(i + 1)]
            x = block(x + skip if x.shape == skip.shape else x)

        return self.conv_out(F.silu(self.norm_out(x)))


# ---------------------------------------------------------------------------
# AutoencoderUL — main model class
# ---------------------------------------------------------------------------


class AutoencoderUL(ModelMixin, ConfigMixin):
    r"""
    Unified Latents (UL) autoencoder.

    Implements the three-component system from `arXiv:2602.17270
    <https://arxiv.org/abs/2602.17270>`_:

    * **Encoder** — deterministic ResNet encoder that produces ``z_clean``,
      then forward-noises to a fixed ``logsnr_0 = 5`` to get ``z_0``.
    * **Prior** — single-level ViT diffusion model trained on latents with an
      *unweighted* ELBO (``w = 1``).  This is required for the bound to be
      valid — the decoder uses sigmoid reweighting instead.
    * **Decoder** — UVit diffusion model in image space conditioned on ``z_0``
      via cross-attention, trained with a sigmoid-reweighted ELBO.

    Stage 1 trains all three components jointly.  Stage 2 freezes the encoder
    and decoder and trains a larger *base model* on the frozen ``z_clean``
    latents using the same logsnr schedule.

    Parameters:
        in_channels (`int`, defaults to 3):
            Number of image channels.
        latent_channels (`int`, defaults to 32):
            Number of latent channels.  The paper notes performance is
            insensitive to values in [16, 64].
        encoder_block_out_channels (`tuple[int]`):
            Per-level channel counts for the ResNet encoder.
        encoder_num_res_blocks (`int`):
            ResNet blocks per encoder level (an extra block is added in the
            final level).
        prior_hidden_dim (`int`):
            Hidden dimension of the ViT prior (paper: 1024).
        prior_num_layers (`int`):
            Number of transformer layers in the prior (paper: 8).
        decoder_conv_channels (`tuple[int]`):
            Convolutional channel counts in the UVit decoder.
        decoder_transformer_dim (`int`):
            Hidden dimension of the decoder transformer (paper: 1024).
        decoder_num_transformer_layers (`int`):
            Number of decoder transformer layers (paper: 8).
        logsnr_0 (`float`):
            Fixed encoder output log-SNR, ``λ(0) = 5`` by default.
            Gives ``α_0 ≈ 0.993``, ``σ_0 ≈ 0.084``.
        latent_logsnr_min (`float`):
            Minimum log-SNR for the latent (prior) noise schedule (t = 1).
        image_logsnr_max (`float`):
            Maximum log-SNR for the image (decoder) noise schedule (t = 0).
        image_logsnr_min (`float`):
            Minimum log-SNR for the image (decoder) noise schedule (t = 1).
        decoder_loss_factor (`float`):
            ``c_lf`` from the paper.  Controls decoder loss scale and thus
            the latent bitrate / quality trade-off.  Sweep 1.25 – 1.7; lower
            values are easier to model.
        decoder_sigmoid_bias (`float`):
            ``b`` from the paper sigmoid weighting.  Sweep 2.0 – 5.0;
            entangled with ``decoder_loss_factor``.

    Example::

        >>> from diffusers import AutoencoderUL
        >>> vae = AutoencoderUL()
        >>> # Stage-1 training step
        >>> losses = vae.compute_loss(pixel_values)
        >>> losses.loss.backward()
        >>> # Inference: encode then decode
        >>> enc = vae.encode(pixel_values)
        >>> image = vae.decode(enc.z_0).sample
    """

    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        in_channels: int = 3,
        latent_channels: int = 32,
        encoder_block_out_channels: Tuple[int, ...] = (128, 256, 512, 512),
        encoder_num_res_blocks: int = 2,
        prior_hidden_dim: int = 1024,
        prior_num_layers: int = 8,
        prior_num_heads: int = 16,
        prior_dropout: float = 0.0,
        decoder_conv_channels: Tuple[int, ...] = (128, 256, 512),
        decoder_transformer_dim: int = 1024,
        decoder_num_transformer_layers: int = 8,
        decoder_num_heads: int = 16,
        decoder_dropout: float = 0.1,
        norm_groups: int = 32,
        logsnr_0: float = 5.0,
        latent_logsnr_min: float = -10.0,
        image_logsnr_max: float = 10.0,
        image_logsnr_min: float = -10.0,
        decoder_loss_factor: float = 1.5,
        decoder_sigmoid_bias: float = 3.0,
    ):
        super().__init__()

        # Precompute fixed noise constants for the encoder
        self.register_buffer(
            "_alpha_0", torch.sqrt(torch.sigmoid(torch.tensor(logsnr_0))), persistent=False
        )
        self.register_buffer(
            "_sigma_0", torch.sqrt(torch.sigmoid(torch.tensor(-logsnr_0))), persistent=False
        )

        self.encoder = _ResNetEncoder(
            in_channels=in_channels,
            latent_channels=latent_channels,
            block_out_channels=encoder_block_out_channels,
            num_res_blocks=encoder_num_res_blocks,
            norm_groups=norm_groups,
        )

        self.prior = _ULPrior(
            latent_channels=latent_channels,
            hidden_dim=prior_hidden_dim,
            num_layers=prior_num_layers,
            num_heads=prior_num_heads,
            dropout=prior_dropout,
        )

        self.decoder = _ULDecoder(
            out_channels=in_channels,
            latent_channels=latent_channels,
            conv_channels=decoder_conv_channels,
            transformer_dim=decoder_transformer_dim,
            num_transformer_layers=decoder_num_transformer_layers,
            num_heads=decoder_num_heads,
            dropout=decoder_dropout,
            norm_groups=norm_groups,
        )

    # ------------------------------------------------------------------
    # Noise schedule helpers
    # ------------------------------------------------------------------

    def _latent_logsnr(self, t: torch.Tensor) -> torch.Tensor:
        """Log-SNR for the latent (prior) schedule at time t ∈ [0, 1].

        At t=0, logsnr = logsnr_0 (matches encoder noise level).
        At t=1, logsnr = latent_logsnr_min (≈ fully noised).
        """
        return _logsnr_linear(t, self.config.logsnr_0, self.config.latent_logsnr_min)

    def _image_logsnr(self, t: torch.Tensor) -> torch.Tensor:
        """Log-SNR for the image (decoder) schedule at time t ∈ [0, 1]."""
        return _logsnr_linear(t, self.config.image_logsnr_max, self.config.image_logsnr_min)

    def _dlambda_dt(self, space: str) -> float:
        """Constant dλ/dt for the linear log-SNR schedule (< 0)."""
        if space == "latent":
            return self.config.latent_logsnr_min - self.config.logsnr_0
        return self.config.image_logsnr_min - self.config.image_logsnr_max

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @apply_forward_hook
    def encode(self, x: torch.Tensor, generator: Optional[torch.Generator] = None) -> ULEncoderOutput:
        """Encode images into UL latents.

        Args:
            x: Image tensor ``(B, C, H, W)`` in ``[-1, 1]``.
            generator: Optional RNG for the forward-noising step.

        Returns:
            :class:`ULEncoderOutput` with ``z_clean`` and ``z_0``.
        """
        z_clean = self.encoder(x)
        eps = randn_tensor(z_clean.shape, generator=generator, device=z_clean.device, dtype=z_clean.dtype)
        z_0 = self._alpha_0 * z_clean + self._sigma_0 * eps
        return ULEncoderOutput(z_clean=z_clean, z_0=z_0)

    @apply_forward_hook
    def decode(
        self,
        z_0: torch.Tensor,
        num_inference_steps: int = 50,
        generator: Optional[torch.Generator] = None,
        return_dict: bool = True,
    ) -> DecoderOutput:
        """Decode UL latents to images using DDIM sampling in image space.

        Args:
            z_0:                Noised latent ``(B, C_lat, H_lat, W_lat)``.
            num_inference_steps: Number of DDIM steps.
            generator:          Optional RNG.
            return_dict:        Whether to return :class:`DecoderOutput`.

        Returns:
            :class:`DecoderOutput` with ``sample`` in ``[-1, 1]``.
        """
        B = z_0.shape[0]
        device = z_0.device
        dtype = z_0.dtype

        # Determine image spatial size from latent (16× upscale)
        downsample_factor = 2 ** len(self.config.decoder_conv_channels)
        H_img = z_0.shape[-2] * downsample_factor
        W_img = z_0.shape[-1] * downsample_factor

        # Start from pure noise in image space
        x = randn_tensor((B, self.config.in_channels, H_img, W_img), generator=generator, device=device, dtype=dtype)

        # DDIM reverse process: t: 1.0 → 0.0
        timesteps = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device)

        logsnr_max = self.config.image_logsnr_max
        logsnr_min = self.config.image_logsnr_min

        for i in range(num_inference_steps):
            t_now = timesteps[i].expand(B)
            t_next = timesteps[i + 1].expand(B)

            lam_now = _logsnr_linear(t_now, logsnr_max, logsnr_min)
            lam_next = _logsnr_linear(t_next, logsnr_max, logsnr_min)

            alpha_now, sigma_now = _alpha_sigma_from_logsnr(lam_now)
            alpha_next, sigma_next = _alpha_sigma_from_logsnr(lam_next)

            # Predict x_clean
            with torch.no_grad():
                x_pred = self.decoder(x, z_0, t_now)

            # DDIM update
            a_n = _broadcast(alpha_now, x.ndim)
            s_n = _broadcast(sigma_now, x.ndim)
            a_x = _broadcast(alpha_next, x.ndim)
            s_x = _broadcast(sigma_next, x.ndim)

            # eps estimate: (x_t - alpha_t * x_pred) / sigma_t
            eps_pred = (x - a_n * x_pred) / s_n.clamp(min=1e-8)
            x = a_x * x_pred + s_x * eps_pred

        return DecoderOutput(sample=x) if return_dict else (x,)

    def compute_loss(self, x: torch.Tensor) -> ULAutoencoderOutput:
        """Compute the Stage-1 training loss.

        Implements Algorithm 1 from the paper:
          1. Encode x → z_clean, z_0.
          2. Sample random t_prior, compute prior loss (unweighted ELBO).
          3. Sample random t_dec, compute decoder loss (sigmoid-reweighted ELBO).

        The prior uses **w = 1** (unweighted) to ensure the ELBO is a valid
        upper bound on the latent bitrate.  The decoder uses sigmoid weighting
        ``w(λ) = c_lf · sigmoid(b − λ)`` to concentrate capacity on fine details.

        Args:
            x: Image batch ``(B, C, H, W)`` in ``[-1, 1]``.

        Returns:
            :class:`ULAutoencoderOutput` with total loss and individual terms.
        """
        B = x.shape[0]
        device = x.device
        dtype = x.dtype

        # ---- Encode --------------------------------------------------------
        enc = self.encode(x)
        z_clean = enc.z_clean
        z_0 = enc.z_0

        # ---- Prior loss (unweighted ELBO, w=1) ----------------------------
        t_p = torch.rand(B, device=device, dtype=dtype)
        lam_p = self._latent_logsnr(t_p)
        alpha_p, sigma_p = _alpha_sigma_from_logsnr(lam_p)

        eps_p = torch.randn_like(z_clean)
        z_t = _broadcast(alpha_p, z_clean.ndim) * z_clean + _broadcast(sigma_p, z_clean.ndim) * eps_p

        z_pred = self.prior(z_t, t_p)

        # Unweighted continuous-time MSE loss (Eq. 5 in the paper)
        # L_prior = E[ -dλ/dt · exp(λ/2) · ||z_clean - z_pred||² ] / 2
        dlam_dt = self._dlambda_dt("latent")  # negative constant
        scale_p = (-dlam_dt) * torch.exp(lam_p / 2)  # positive, (B,)
        mse_p = (z_clean - z_pred).pow(2).flatten(1).mean(1)  # (B,)
        prior_loss = (scale_p * mse_p / 2).mean()

        # KL at t=1 (boundary term): nearly zero for large |logsnr_min|
        # KL(N(α_1 z, σ_1² I) || N(0, I))
        alpha_1, sigma_1 = _alpha_sigma_from_logsnr(
            torch.tensor(self.config.latent_logsnr_min, device=device, dtype=dtype)
        )
        kl_boundary = 0.5 * (alpha_1**2 * z_clean.pow(2).flatten(1).mean(1) - 1.0 + sigma_1**2 - 2 * sigma_1.log())
        prior_loss = prior_loss + kl_boundary.mean()

        # ---- Decoder loss (sigmoid-reweighted ELBO) -----------------------
        t_d = torch.rand(B, device=device, dtype=dtype)
        lam_d = self._image_logsnr(t_d)
        alpha_d, sigma_d = _alpha_sigma_from_logsnr(lam_d)

        eps_d = torch.randn_like(x)
        x_t = _broadcast(alpha_d, x.ndim) * x + _broadcast(sigma_d, x.ndim) * eps_d

        # Decoder is conditioned on z_0 (detach to prevent gradient flow back
        # through the encoder during the decoder loss computation)
        x_pred = self.decoder(x_t, z_0.detach(), t_d)

        # Sigmoid reweighting: w(λ) = c_lf · sigmoid(b - λ)
        w = self.config.decoder_loss_factor * torch.sigmoid(
            torch.tensor(self.config.decoder_sigmoid_bias, device=device, dtype=dtype) - lam_d
        )
        dlam_dt_d = self._dlambda_dt("image")
        scale_d = (-dlam_dt_d) * torch.exp(lam_d / 2) * w  # (B,)
        mse_d = (x - x_pred).pow(2).flatten(1).mean(1)  # (B,)
        decoder_loss = (scale_d * mse_d / 2).mean()

        total_loss = prior_loss + decoder_loss
        return ULAutoencoderOutput(loss=total_loss, prior_loss=prior_loss, decoder_loss=decoder_loss)

    def _set_gradient_checkpointing(self, module, value=False):
        if hasattr(module, "gradient_checkpointing"):
            module.gradient_checkpointing = value
