"""fast/vae_lean.py must match diffusers AutoencoderKL bit for bit (real FLUX VAE weights).

Run from osor-fluxfill/:  ../.venv/Scripts/python.exe tests/test_vae_lean.py
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fast"))
from diffusers import AutoencoderKL  # noqa: E402
from vae_lean import LeanVAE  # noqa: E402

base = os.path.join(ROOT, "pretrained_weights", "flux-fill-dev")
ref = AutoencoderKL.from_pretrained(base, subfolder="vae", torch_dtype=torch.bfloat16).cuda().eval()
lean = LeanVAE({k: v for k, v in ref.state_dict().items()})

torch.manual_seed(0)
x = (torch.rand(1, 3, 944, 624, device="cuda") * 2 - 1).to(torch.bfloat16)
with torch.no_grad():
    torch.manual_seed(42)
    a = ref.encode(x).latent_dist.sample()
    torch.manual_seed(42)
    b = lean.encode_sample(x)
    print("encode+sample bit-identical:", torch.equal(a, b), "max abs diff", (a.float() - b.float()).abs().max().item())
    z = torch.randn(1, 16, 118, 78, device="cuda", dtype=torch.bfloat16)
    c = ref.decode(z).sample
    d = lean.decode(z)
    print("decode bit-identical:", torch.equal(c, d), "max abs diff", (c.float() - d.float()).abs().max().item())
