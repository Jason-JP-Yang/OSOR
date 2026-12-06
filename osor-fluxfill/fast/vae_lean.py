"""FLUX AutoencoderKL (16-channel) encoder/decoder in plain torch (no diffusers).

Replicates diffusers 0.32.2 AutoencoderKL.encode(...).latent_dist.sample() and
AutoencoderKL.decode(...).sample op for op for the FLUX VAE config
(block_out_channels 128/256/512/512, 2 layers per block, GroupNorm(32, eps 1e-6),
mid-block attention, no quant convs). Weights: dict "encoder.*" / "decoder.*"
in the dtype the model runs in (bfloat16 here).
"""
import torch
import torch.nn.functional as F


class LeanVAE:
    def __init__(self, P, n_levels=4, layers_per_block=2, groups=32):
        self.P = P
        self.n = n_levels
        self.layers = layers_per_block
        self.groups = groups

    def _conv(self, x, name, stride=1, padding=1):
        return F.conv2d(x, self.P[name + ".weight"], self.P[name + ".bias"], stride, padding)

    def _gn(self, x, name):
        return F.group_norm(x, self.groups, self.P[name + ".weight"], self.P[name + ".bias"], 1e-6)

    def _resnet(self, x, p):
        h = self._conv(F.silu(self._gn(x, p + ".norm1")), p + ".conv1")
        h = self._conv(F.silu(self._gn(h, p + ".norm2")), p + ".conv2")
        if p + ".conv_shortcut.weight" in self.P:
            x = self._conv(x, p + ".conv_shortcut", padding=0)
        return x + h  # (x + h) / output_scale_factor(=1.0) is exact

    def _attn(self, x, p):
        residual = x
        b, c, h, w = x.shape
        hs = x.view(b, c, h * w).transpose(1, 2)
        hs = F.group_norm(hs.transpose(1, 2), self.groups, self.P[p + ".group_norm.weight"],
                          self.P[p + ".group_norm.bias"], 1e-6).transpose(1, 2)
        q = F.linear(hs, self.P[p + ".to_q.weight"], self.P[p + ".to_q.bias"])
        k = F.linear(hs, self.P[p + ".to_k.weight"], self.P[p + ".to_k.bias"])
        v = F.linear(hs, self.P[p + ".to_v.weight"], self.P[p + ".to_v.bias"])
        q = q.view(b, -1, 1, c).transpose(1, 2)  # heads = 1, head_dim = channels
        k = k.view(b, -1, 1, c).transpose(1, 2)
        v = v.view(b, -1, 1, c).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        o = o.transpose(1, 2).reshape(b, -1, c).to(q.dtype)
        o = F.linear(o, self.P[p + ".to_out.0.weight"], self.P[p + ".to_out.0.bias"])
        o = o.transpose(-1, -2).reshape(b, c, h, w)
        return o + residual

    def _mid(self, x, p):
        x = self._resnet(x, p + ".resnets.0")
        x = self._attn(x, p + ".attentions.0")
        return self._resnet(x, p + ".resnets.1")

    @torch.no_grad()
    def encode_sample(self, x):
        """encoder -> DiagonalGaussianDistribution(...).sample() with the global RNG."""
        x = self._conv(x, "encoder.conv_in")
        for i in range(self.n):
            for j in range(self.layers):
                x = self._resnet(x, f"encoder.down_blocks.{i}.resnets.{j}")
            if i < self.n - 1:
                x = F.pad(x, (0, 1, 0, 1), mode="constant", value=0)
                x = self._conv(x, f"encoder.down_blocks.{i}.downsamplers.0.conv", stride=2, padding=0)
        x = self._mid(x, "encoder.mid_block")
        x = self._conv(F.silu(self._gn(x, "encoder.conv_norm_out")), "encoder.conv_out")
        mean, logvar = torch.chunk(x, 2, dim=1)
        logvar = torch.clamp(logvar, -30.0, 20.0)
        std = torch.exp(0.5 * logvar)
        sample = torch.randn(mean.shape, generator=None, device=x.device, dtype=x.dtype, layout=torch.strided)
        return mean + std * sample

    @torch.no_grad()
    def decode(self, z):
        x = self._conv(z, "decoder.conv_in")
        x = self._mid(x, "decoder.mid_block")
        for i in range(self.n):
            for j in range(self.layers + 1):
                x = self._resnet(x, f"decoder.up_blocks.{i}.resnets.{j}")
            if i < self.n - 1:
                x = F.interpolate(x, scale_factor=2.0, mode="nearest")
                x = self._conv(x, f"decoder.up_blocks.{i}.upsamplers.0.conv")
        return self._conv(F.silu(self._gn(x, "decoder.conv_norm_out")), "decoder.conv_out")
