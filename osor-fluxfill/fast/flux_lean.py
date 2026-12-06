"""FLUX.1 Fill transformer forward pass in plain torch (no diffusers / peft).

Replicates diffusers 0.32.2 FluxTransformer2DModel op for op (same ops, dtypes
and order), plus the OSOR Phase II changes: a 68-channel output head and
unmerged rank-64 LoRA computed in fp32 like PEFT. With the same weights it
produces bit-identical outputs to the diffusers + PEFT path.

Block weights arrive as views into a GPU buffer (see osor_fast.BlockStreamer):
    <linear>.weight        float8_e4m3fn [out, in]
    <linear>.weight_scale  float32 [out, 1]   (per-row scale)
    <linear>.bias          bfloat16 [out]
    <linear>.lora_A/_B     float32            (only for LoRA targets)
    attn.norm_*.weight     bfloat16           (RMSNorm)
"""
import math

import torch
import torch.nn.functional as F

BF16 = torch.bfloat16


def pack_latents(x, b, c, h, w):
    x = x.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, (h // 2) * (w // 2), c * 4)


def unpack_latents(x, h, w):
    b, _, c = x.shape
    x = x.view(b, h // 2, w // 2, c // 4, 2, 2).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(b, c // 4, h, w)


def _timestep_embedding(t, dim=256, max_period=10000):
    # diffusers get_timestep_embedding(flip_sin_to_cos=True, downscale_freq_shift=0, scale=1)
    half = dim // 2
    exponent = -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
    exponent = exponent / (half - 0)
    emb = torch.exp(exponent)
    emb = t[:, None].float() * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    return torch.cat([emb[:, half:], emb[:, :half]], dim=-1)


def _rope(ids, axes_dim, theta=10000):
    # diffusers FluxPosEmbed with get_1d_rotary_pos_embed(use_real=True, repeat_interleave_real=True, float64)
    pos = ids.float()
    cos_out, sin_out = [], []
    for i, d in enumerate(axes_dim):
        freqs = 1.0 / (float(theta) ** (torch.arange(0, d, 2, dtype=torch.float64, device=pos.device)[: d // 2] / d))
        freqs = torch.outer(pos[:, i], freqs)
        cos_out.append(freqs.cos().repeat_interleave(2, dim=1).float())
        sin_out.append(freqs.sin().repeat_interleave(2, dim=1).float())
    return torch.cat(cos_out, dim=-1), torch.cat(sin_out, dim=-1)


def _apply_rope(x, rope):
    cos, sin = rope[0][None, None], rope[1][None, None]
    x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    x_rot = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
    return (x.float() * cos + x_rot.float() * sin).to(x.dtype)


def _rms(x, w, eps=1e-6):
    variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return x.to(w.dtype) * w


class LeanFlux:
    def __init__(self, head, meta, device, max_linear_numel):
        self.P = head
        self.heads = meta["num_attention_heads"]
        self.head_dim = meta["attention_head_dim"]
        self.dim = self.heads * self.head_dim
        self.axes = meta["axes_dims_rope"]
        self.n_double = meta["num_layers"]
        self.n_single = meta["num_single_layers"]
        self.lora_scaling = meta["lora_scaling"]
        # reusable dequantization buffer: no allocator growth while streaming
        self.s16 = torch.empty(max_linear_numel, dtype=BF16, device=device)

    def release_scratch(self):
        self.s16 = None

    # -- linear layers ---------------------------------------------------------------
    def _dense(self, x, name):
        return F.linear(x, self.P[name + ".weight"], self.P[name + ".bias"])

    def _lin(self, x, W, name):
        w8 = W[name + ".weight"]
        out_f, in_f = w8.shape
        n = out_f * in_f
        w16 = self.s16[:n].view(out_f, in_f)
        w16.copy_(w8)                          # fp8 -> bf16 is exact
        w16.mul_(W[name + ".weight_scale"])    # bf16 x fp32 computes in fp32, rounds once to bf16:
        #                                        identical to (w8.float() * scale).to(bf16), 2.3x less traffic
        y = F.linear(x, w16, W.get(name + ".bias"))
        A = W.get(name + ".lora_A")
        if A is not None:
            xa = x.to(A.dtype)
            y = (y + F.linear(F.linear(xa, A), W[name + ".lora_B"]) * self.lora_scaling).to(x.dtype)
        return y

    def _heads(self, t):
        return t.view(t.shape[0], -1, self.heads, self.head_dim).transpose(1, 2)

    # -- blocks ----------------------------------------------------------------------
    def _double(self, W, hs, ehs, temb, rope):
        D = self.dim
        e = self._lin(F.silu(temb), W, "norm1.linear")
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = e.chunk(6, dim=1)
        nhs = F.layer_norm(hs, (D,), None, None, 1e-6) * (1 + scale_msa[:, None]) + shift_msa[:, None]
        e = self._lin(F.silu(temb), W, "norm1_context.linear")
        c_shift_msa, c_scale_msa, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = e.chunk(6, dim=1)
        nehs = F.layer_norm(ehs, (D,), None, None, 1e-6) * (1 + c_scale_msa[:, None]) + c_shift_msa[:, None]

        q = self._heads(self._lin(nhs, W, "attn.to_q"))
        k = self._heads(self._lin(nhs, W, "attn.to_k"))
        v = self._heads(self._lin(nhs, W, "attn.to_v"))
        q = _rms(q, W["attn.norm_q.weight"])
        k = _rms(k, W["attn.norm_k.weight"])
        eq = self._heads(self._lin(nehs, W, "attn.add_q_proj"))
        ek = self._heads(self._lin(nehs, W, "attn.add_k_proj"))
        ev = self._heads(self._lin(nehs, W, "attn.add_v_proj"))
        eq = _rms(eq, W["attn.norm_added_q.weight"])
        ek = _rms(ek, W["attn.norm_added_k.weight"])
        q = torch.cat([eq, q], dim=2)
        k = torch.cat([ek, k], dim=2)
        v = torch.cat([ev, v], dim=2)
        q = _apply_rope(q, rope)
        k = _apply_rope(k, rope)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        o = o.transpose(1, 2).reshape(hs.shape[0], -1, self.heads * self.head_dim).to(q.dtype)
        Le = ehs.shape[1]
        eo, o = o[:, :Le], o[:, Le:]
        o = self._lin(o, W, "attn.to_out.0")
        eo = self._lin(eo, W, "attn.to_add_out")

        hs = hs + gate_msa.unsqueeze(1) * o
        nhs = F.layer_norm(hs, (D,), None, None, 1e-6) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        ff = self._lin(F.gelu(self._lin(nhs, W, "ff.net.0.proj"), approximate="tanh"), W, "ff.net.2")
        hs = hs + gate_mlp.unsqueeze(1) * ff

        ehs = ehs + c_gate_msa.unsqueeze(1) * eo
        nehs = F.layer_norm(ehs, (D,), None, None, 1e-6) * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
        cff = self._lin(F.gelu(self._lin(nehs, W, "ff_context.net.0.proj"), approximate="tanh"), W,
                        "ff_context.net.2")
        ehs = ehs + c_gate_mlp.unsqueeze(1) * cff
        return ehs, hs

    def _single(self, W, hs, temb, rope):
        residual = hs
        e = self._lin(F.silu(temb), W, "norm.linear")
        shift, scale, gate = e.chunk(3, dim=1)
        nhs = F.layer_norm(hs, (self.dim,), None, None, 1e-6) * (1 + scale[:, None]) + shift[:, None]
        mlp = F.gelu(self._lin(nhs, W, "proj_mlp"), approximate="tanh")
        q = self._heads(self._lin(nhs, W, "attn.to_q"))
        k = self._heads(self._lin(nhs, W, "attn.to_k"))
        v = self._heads(self._lin(nhs, W, "attn.to_v"))
        q = _rms(q, W["attn.norm_q.weight"])
        k = _rms(k, W["attn.norm_k.weight"])
        q = _apply_rope(q, rope)
        k = _apply_rope(k, rope)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        o = o.transpose(1, 2).reshape(hs.shape[0], -1, self.heads * self.head_dim).to(q.dtype)
        hs = torch.cat([o, mlp], dim=2)
        hs = gate.unsqueeze(1) * self._lin(hs, W, "proj_out")
        return residual + hs

    # -- full forward ----------------------------------------------------------------
    @torch.no_grad()
    def forward(self, hidden_states, timestep, encoder_hidden_states, pooled, txt_ids, img_ids, guidance, blocks):
        """blocks: object with get(i) -> weight dict and done(i); i runs over double then single blocks."""
        P = self.P
        hs = self._dense(hidden_states, "x_embedder")
        timestep = timestep.to(hs.dtype) * 1000
        guidance = guidance.to(hs.dtype) * 1000
        te = _timestep_embedding(timestep).to(dtype=pooled.dtype)
        te = self._dense(F.silu(self._dense(te, "time_text_embed.timestep_embedder.linear_1")),
                         "time_text_embed.timestep_embedder.linear_2")
        ge = _timestep_embedding(guidance).to(dtype=pooled.dtype)
        ge = self._dense(F.silu(self._dense(ge, "time_text_embed.guidance_embedder.linear_1")),
                         "time_text_embed.guidance_embedder.linear_2")
        pe = self._dense(F.silu(self._dense(pooled, "time_text_embed.text_embedder.linear_1")),
                         "time_text_embed.text_embedder.linear_2")
        temb = (te + ge) + pe
        ehs = self._dense(encoder_hidden_states, "context_embedder")
        rope = _rope(torch.cat((txt_ids, img_ids), dim=0), self.axes)

        for i in range(self.n_double):
            ehs, hs = self._double(blocks.get(i), hs, ehs, temb, rope)
            blocks.done(i)
        hs = torch.cat([ehs, hs], dim=1)
        for j in range(self.n_single):
            i = self.n_double + j
            hs = self._single(blocks.get(i), hs, temb, rope)
            blocks.done(i)
        hs = hs[:, ehs.shape[1]:, ...]

        emb = self._dense(F.silu(temb).to(hs.dtype), "norm_out.linear")
        scale, shift = torch.chunk(emb, 2, dim=1)
        hs = F.layer_norm(hs, (self.dim,), None, None, 1e-6) * (1 + scale)[:, None, :] + shift[:, None, :]
        return self._dense(hs, "proj_out")
