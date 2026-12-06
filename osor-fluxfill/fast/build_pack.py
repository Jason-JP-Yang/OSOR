#!/usr/bin/env python3
"""Build the OSOR runtime weight pack used by fast/osor_fast.py (one-time, offline).

Collects everything the runtime needs into one execution-ordered file:
  head   : fixed prompt embedding, transformer embedders + 68-channel Phase II head (bf16),
           FLUX VAE (bf16, as AutoencoderKL.from_pretrained(torch_dtype=bfloat16) loads it)
  blocks : per DiT block, fp8 row-wise weights + fp32 scales + bf16 biases,
           OSOR LoRA A/B in fp32 (as PEFT keeps them), RMSNorm weights
The tensors come from scripts/inference_enhance_lowvram.build_transformer, so the
values are exactly those of the tested low-VRAM path (and its fp8 cache, if present).

Usage (from osor-fluxfill/):
  ../.venv/Scripts/python.exe fast/build_pack.py
"""
import argparse
import itertools
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from pack_format import write_pack  # noqa: E402

BF16 = torch.bfloat16


def _sig(path):
    st = os.stat(path)
    return [os.path.basename(path), st.st_size, int(st.st_mtime)]


def collect(base, weights, prompt, cache_path=None, lora_rank=64, lora_alpha=64, device="cuda"):
    import inference_enhance_lowvram as low  # diffusers is needed only here, at build time
    from safetensors import safe_open

    tr = low.build_transformer(base, weights, "fp8", lora_rank, lora_alpha, device, cache_path)
    cfg = tr.config
    block_prefixes = ("transformer_blocks.", "single_transformer_blocks.")

    head = []
    pe = torch.load(prompt, map_location="cpu", weights_only=True)
    head.append(("prompt.embeds", pe["prompt_embeds"].to(BF16, copy=True)))
    head.append(("prompt.pooled", pe["pooled_prompt_embeds"].to(BF16, copy=True)))
    for name, p in itertools.chain(tr.named_parameters(), tr.named_buffers()):
        if not name.startswith(block_prefixes):
            head.append(("tr." + name, p.detach().to("cpu", copy=True)))
    vae_file = os.path.join(base, "vae", "diffusion_pytorch_model.safetensors")
    with safe_open(vae_file, framework="pt", device="cpu") as f:
        for k in f.keys():
            head.append(("vae." + k, f.get_tensor(k).to(BF16, copy=True)))

    units, max_numel, lora_scaling = [("head", head)], 0, 1.0
    for kind, blocks in (("double", tr.transformer_blocks), ("single", tr.single_transformer_blocks)):
        for i, blk in enumerate(blocks):
            ts = []
            for mname, m in blk.named_modules():
                if isinstance(m, low.StreamedLinear):
                    ts.append((f"{mname}.weight", m.weight_cpu))
                    ts.append((f"{mname}.weight_scale", m.scale.detach().cpu()))
                    if m.bias is not None:
                        ts.append((f"{mname}.bias", m.bias.detach().cpu()))
                    if m.lora_A is not None:
                        ts.append((f"{mname}.lora_A", m.lora_A.detach().cpu()))
                        ts.append((f"{mname}.lora_B", m.lora_B.detach().cpu()))
                        lora_scaling = m.lora_scaling
                    max_numel = max(max_numel, m.in_features * m.out_features)
            for pname, p in blk.named_parameters():  # RMSNorm weights
                ts.append((pname, p.detach().cpu()))
            units.append((f"{kind}.{i}", ts))

    import json
    with open(os.path.join(base, "vae", "config.json"), encoding="utf-8") as f:
        vcfg = json.load(f)
    meta = {
        "num_layers": cfg.num_layers, "num_single_layers": cfg.num_single_layers,
        "num_attention_heads": cfg.num_attention_heads, "attention_head_dim": cfg.attention_head_dim,
        "axes_dims_rope": list(cfg.axes_dims_rope), "lora_scaling": lora_scaling, "max_linear_numel": max_numel,
        "vae": {k: vcfg[k] for k in ("block_out_channels", "layers_per_block", "norm_num_groups", "scaling_factor",
                                     "shift_factor", "latent_channels")},
        "sources": {"base_shards": [_sig(s) for s in low._transformer_shards(base)], "weights": _sig(weights),
                    "prompt": _sig(prompt), "vae": _sig(vae_file)},
        "quantization": "float8_e4m3fn per-output-row absmax scale (block linears only)",
    }
    return meta, units


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="pretrained_weights/flux-fill-dev")
    ap.add_argument("--weights", default="weights/fluxfill_phase2.pth")
    ap.add_argument("--prompt", default="pretrained_weights/fixed_prompt_embeds.pt")
    ap.add_argument("--fp8_cache", default=None, help="fp8 cache from inference_enhance_lowvram (default: auto)")
    ap.add_argument("--out", default="pretrained_weights/osor-flux-phase2-fp8.osorpack")
    a = ap.parse_args()
    cache = a.fp8_cache or os.path.normpath(a.base) + "-fp8-rowwise.safetensors"
    t0 = time.time()
    meta, units = collect(a.base, a.weights, a.prompt, cache)
    t1 = time.time()
    header, data_start = write_pack(a.out + ".tmp", meta, units)
    os.replace(a.out + ".tmp", a.out)
    print(f"collected in {t1 - t0:.1f}s, wrote {a.out} ({os.path.getsize(a.out) / 2**30:.2f} GiB, "
          f"{len(header['units'])} units) in {time.time() - t1:.1f}s")


if __name__ == "__main__":
    main()
