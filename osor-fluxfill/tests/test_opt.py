"""Prefetch and fp8 weight cache must not change the numbers (tiny FLUX)."""
import os
import sys
import tempfile

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # osor-fluxfill/
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)
from diffusers import FluxTransformer2DModel  # noqa: E402
from src.models.generator_enhance import FluxGeneratorEnhance  # noqa: E402
import inference_enhance_lowvram as low  # noqa: E402

torch.manual_seed(0)
RANK = 4
LORA_MODULES = ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2",
                "proj_mlp", "single_transformer_blocks.*.proj_out"]
tmp = tempfile.mkdtemp()
FluxTransformer2DModel(patch_size=1, in_channels=384, out_channels=64, num_layers=2, num_single_layers=3,
                       attention_head_dim=16, num_attention_heads=2, joint_attention_dim=64,
                       pooled_projection_dim=32, guidance_embeds=True, axes_dims_rope=(4, 6, 6)
                       ).save_pretrained(os.path.join(tmp, "transformer"), max_shard_size="300KB")
ref = FluxGeneratorEnhance(tmp, lora_rank=RANK, lora_modules=LORA_MODULES, weight_dtype=torch.bfloat16)
with torch.no_grad():
    for n, p in ref.named_parameters():
        if "lora_B" in n or n == "transformer.base_model.model.proj_out.weight":
            p.normal_(0, 0.05)
sd = ref.state_dict()
ckpt = os.path.join(tmp, "phase2.pth")
torch.save({k: sd[k].float() for k in sd if "lora_" in k or k.startswith("transformer.base_model.model.proj_out.")}, ckpt)
ref = ref.cuda().eval()

B, L, T = 1, 64, 8
kw = dict(timestep=torch.full((B,), 0.4, device="cuda", dtype=torch.bfloat16),
          encoder_hidden_states=torch.randn(B, T, 64, device="cuda", dtype=torch.bfloat16),
          pooled_projections=torch.randn(B, 32, device="cuda", dtype=torch.bfloat16),
          txt_ids=torch.zeros(T, 3, device="cuda", dtype=torch.bfloat16),
          img_ids=torch.randint(0, 8, (L, 3), device="cuda").to(torch.bfloat16),
          guidance=torch.full((B,), 30.0, device="cuda"), return_dict=False)
x = torch.randn(B, L, 384, device="cuda", dtype=torch.bfloat16)
cache = os.path.join(tmp, "cache-fp8.safetensors")


def run(mode, depth, cache_path=None):
    G = low.StreamedGenerator(low.build_transformer(tmp, ckpt, mode, RANK, RANK, "cuda", cache_path),
                              prefetch_depth=depth).eval()
    with torch.no_grad():
        v, a = G(hidden_states=x, **kw)
        v2, a2 = G(hidden_states=x, **kw)  # second call: prefetcher restarts cleanly
    assert torch.equal(v, v2) and torch.equal(a, a2)
    return torch.cat([v, a], -1).float()


with torch.no_grad():
    r = torch.cat(ref(hidden_states=x, **kw), -1).float()
bf16 = run("bf16", 2)
print("bf16 + prefetch vs PEFT reference: max abs diff", (bf16 - r).abs().max().item())
A = run("fp8", 0)
Bp = run("fp8", 2)
C = run("fp8", 2, cache)  # builds the cache
assert os.path.exists(cache)
D = run("fp8", 2, cache)  # loads the cache
for name, t in (("prefetch", Bp), ("cache build", C), ("cache load", D)):
    print(f"fp8 {name} vs fp8 plain: bit-identical = {torch.equal(t, A)}")
