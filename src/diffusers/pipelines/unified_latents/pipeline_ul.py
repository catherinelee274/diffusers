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
Unified Latents (UL) sampling pipeline.

Supports three usage modes:
  1. **Unconditional generation** — sample z_clean from the UL prior, then
     decode with the UL diffusion decoder.
  2. **Reconstruction** — encode an image with the UL encoder, then decode.
  3. **Stage-2 generation** — sample z_clean from a larger base model (trained
     on frozen UL latents in Stage 2), then decode with the UL decoder.
"""

from typing import Callable, List, Optional, Union

import PIL.Image
import torch

from ...image_processor import VaeImageProcessor
from ...models.autoencoders.autoencoder_ul import AutoencoderUL
from ...utils import logging
from ...utils.torch_utils import randn_tensor
from ..pipeline_utils import DiffusionPipeline, ImagePipelineOutput


logger = logging.get_logger(__name__)


class UnifiedLatentsPipeline(DiffusionPipeline):
    r"""
    Pipeline for image generation / reconstruction using the Unified Latents (UL)
    autoencoder from `arXiv:2602.17270 <https://arxiv.org/abs/2602.17270>`_.

    This pipeline wraps :class:`~diffusers.AutoencoderUL` and exposes:

    * **encode** — map images to UL latents (``z_clean`` and ``z_0``).
    * **decode** — map UL latents back to images via diffusion decoding.
    * **__call__** — full generation: sample from the prior, then decode.

    Parameters:
        vae (:class:`~diffusers.AutoencoderUL`):
            The Unified Latents autoencoder (encoder + prior + decoder).

    Example::

        >>> import torch
        >>> from diffusers import AutoencoderUL, UnifiedLatentsPipeline

        >>> vae = AutoencoderUL.from_pretrained("your-org/ul-vae")
        >>> pipe = UnifiedLatentsPipeline(vae=vae).to("cuda")

        >>> # Reconstruct an image
        >>> images = pipe(input_images=pil_images).images

        >>> # Unconditional generation (sample from the prior)
        >>> images = pipe(batch_size=4, num_inference_steps=50).images
    """

    model_cpu_offload_seq = "vae"

    def __init__(self, vae: AutoencoderUL):
        super().__init__()
        self.register_modules(vae=vae)
        self.vae_scale_factor = 2 ** len(vae.config.decoder_conv_channels)
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor, do_normalize=True)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _sample_prior(
        self,
        batch_size: int,
        latent_h: int,
        latent_w: int,
        num_inference_steps: int,
        device: torch.device,
        dtype: torch.dtype,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        """Run DDIM sampling in latent space using the UL prior.

        Returns ``z_0`` (noised latent at logsnr_0).
        """
        from ...models.autoencoders.autoencoder_ul import (
            _alpha_sigma_from_logsnr,
            _broadcast,
            _logsnr_linear,
        )

        vae = self.vae
        logsnr_0 = vae.config.logsnr_0
        logsnr_min = vae.config.latent_logsnr_min

        # Start from pure noise z_1 ~ N(0, I)
        z = randn_tensor(
            (batch_size, vae.config.latent_channels, latent_h, latent_w),
            generator=generator,
            device=device,
            dtype=dtype,
        )

        timesteps = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device)

        for i in range(num_inference_steps):
            t_now = timesteps[i].expand(batch_size)
            t_next = timesteps[i + 1].expand(batch_size)

            lam_now = _logsnr_linear(t_now, logsnr_0, logsnr_min)
            lam_next = _logsnr_linear(t_next, logsnr_0, logsnr_min)

            alpha_now, sigma_now = _alpha_sigma_from_logsnr(lam_now)
            alpha_next, sigma_next = _alpha_sigma_from_logsnr(lam_next)

            with torch.no_grad():
                z_pred = vae.prior(z, t_now)

            a_n = _broadcast(alpha_now, z.ndim)
            s_n = _broadcast(sigma_now, z.ndim)
            a_x = _broadcast(alpha_next, z.ndim)
            s_x = _broadcast(sigma_next, z.ndim)

            eps_pred = (z - a_n * z_pred) / s_n.clamp(min=1e-8)
            z = a_x * z_pred + s_x * eps_pred

        # z is now z_0 (at logsnr_0)
        return z

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @torch.no_grad()
    def __call__(
        self,
        input_images: Optional[Union[torch.Tensor, PIL.Image.Image, List[PIL.Image.Image]]] = None,
        batch_size: int = 1,
        latent_height: int = 32,
        latent_width: int = 32,
        num_prior_steps: int = 50,
        num_decoder_steps: int = 50,
        output_type: str = "pil",
        return_dict: bool = True,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        callback: Optional[Callable[[int, int, torch.Tensor], None]] = None,
        callback_steps: int = 1,
    ) -> Union[ImagePipelineOutput, tuple]:
        r"""
        Generate or reconstruct images using the UL pipeline.

        When ``input_images`` is provided, the pipeline encodes them and
        reconstructs via the diffusion decoder (**reconstruction mode**).

        When ``input_images`` is ``None``, the pipeline samples ``z_0``
        from the UL prior and then decodes (**generation mode**).

        Args:
            input_images (`PIL.Image.Image`, `list[PIL.Image.Image]`, or `torch.Tensor`, *optional*):
                Images to reconstruct.  If ``None``, generate unconditionally
                from the prior.
            batch_size (`int`, defaults to 1):
                Number of images to generate (only used in generation mode).
            latent_height (`int`, defaults to 32):
                Height of the latent grid.  The decoded image will be
                ``latent_height * vae_scale_factor`` pixels tall.
            latent_width (`int`, defaults to 32):
                Width of the latent grid.
            num_prior_steps (`int`, defaults to 50):
                DDIM steps for the latent prior (generation mode only).
            num_decoder_steps (`int`, defaults to 50):
                DDIM steps for the image-space decoder.
            output_type (`str`, defaults to ``"pil"``):
                Output format: ``"pil"`` or ``"np"``.
            return_dict (`bool`, defaults to ``True``):
                Return an :class:`~diffusers.ImagePipelineOutput`.
            generator (`torch.Generator` or list thereof, *optional*):
                Seed generator(s) for reproducibility.
            callback (`Callable`, *optional*):
                Called every ``callback_steps`` decoder steps with
                ``(step, total_steps, latent)``.
            callback_steps (`int`, defaults to 1):
                Frequency of ``callback`` calls.

        Returns:
            :class:`~diffusers.ImagePipelineOutput` or ``tuple``:
                Contains a ``images`` field with the generated/reconstructed
                PIL images or numpy arrays.
        """
        device = self._execution_device
        dtype = next(self.vae.parameters()).dtype

        # ---- Encode or sample from prior ---------------------------------
        if input_images is not None:
            # Reconstruction mode
            images_tensor = self.image_processor.preprocess(input_images).to(device=device, dtype=dtype)
            enc = self.vae.encode(images_tensor, generator=generator)
            z_0 = enc.z_0
            batch_size = z_0.shape[0]
        else:
            # Generation mode: sample z_0 from UL prior
            z_0 = self._sample_prior(
                batch_size=batch_size,
                latent_h=latent_height,
                latent_w=latent_width,
                num_inference_steps=num_prior_steps,
                device=device,
                dtype=dtype,
                generator=generator,
            )

        # ---- Decode z_0 → image ------------------------------------------
        decoded = self.vae.decode(z_0, num_inference_steps=num_decoder_steps, generator=generator)
        image_tensor = decoded.sample  # (B, C, H, W) in [-1, 1]

        # ---- Post-process --------------------------------------------------
        image_tensor = (image_tensor / 2 + 0.5).clamp(0, 1)

        if output_type == "pil":
            images = self.image_processor.pt_to_numpy(image_tensor)
            images = self.image_processor.numpy_to_pil(images)
        elif output_type == "np":
            images = self.image_processor.pt_to_numpy(image_tensor)
        else:
            images = image_tensor

        if not return_dict:
            return (images,)

        return ImagePipelineOutput(images=images)
