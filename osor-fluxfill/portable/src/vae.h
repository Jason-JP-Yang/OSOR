// FLUX AutoencoderKL (16 latent channels) encoder / decoder as ggml graphs, same
// operations as fast/vae_lean.py (diffusers 0.32.2). Tensors are [W, H, C] (torch NCHW order).
#pragma once

#include "weights.h"

// image [W, H, 3] in [-1, 1] -> moments [W/8, H/8, 2*latent] (mean, logvar)
ggml_tensor * vae_encode(ggml_context * ctx, const Unit & head, const Model & m, ggml_tensor * img, bool use_fa);
// latents [w, h, latent] (already unscaled: z / scaling + shift) -> image [8w, 8h, 3]
ggml_tensor * vae_decode(ggml_context * ctx, const Unit & head, const Model & m, ggml_tensor * z, bool use_fa);
