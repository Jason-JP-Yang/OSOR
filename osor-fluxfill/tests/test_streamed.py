"""Check StreamedGenerator against the reference FluxGeneratorEnhance (PEFT) on a tiny FLUX."""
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
LORA_MODULES = ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2",
                "proj_mlp", "single_transformer_blocks.*.proj_out"]
RANK = 4
tmp = tempfile.mkdtemp()
base = FluxTransformer2DModel(
    patch_size=1, in_channels=384, out_channels=64, num_layers=2, num_single_layers=3,
    attention_head_dim=16, num_attention_heads=2, joint_attention_dim=64,
    pooled_projection_dim=32, guidance_embeds=True, axes_dims_rope=(4, 6, 6),
)
base.save_pretrained(os.path.join(tmp, "transformer"), max_shard_size="300KB")
print("shards:", sorted(os.listdir(os.path.join(tmp, "transformer"))))

ref = FluxGeneratorEnhance(tmp, lora_rank=RANK, lora_modules=LORA_MODULES, weight_dtype=torch.bfloat16)
with torch.no_grad():
    for n, p in ref.named_parameters():
        if "lora_B" in n or n == "transformer.base_model.model.proj_out.weight":
            p.normal_(0, 0.05)
keep = [k for k in ref.state_dict() if "lora_" in k or k.startswith("transformer.base_model.model.proj_out.")]
ckpt = {k: ref.state_dict()[k].float() for k in keep}
ckpt_path = os.path.join(tmp, "phase2.pth")
torch.save(ckpt, ckpt_path)
print("ckpt keys:", len(ckpt))
ref = ref.cuda().eval()

B, L, T = 1, 64, 8
kw = dict(
    timestep=torch.full((B,), 0.4, device="cuda", dtype=torch.bfloat16),
    encoder_hidden_states=torch.randn(B, T, 64, device="cuda", dtype=torch.bfloat16),
    pooled_projections=torch.randn(B, 32, device="cuda", dtype=torch.bfloat16),
    txt_ids=torch.zeros(T, 3, device="cuda", dtype=torch.bfloat16),
    img_ids=torch.randint(0, 8, (L, 3), device="cuda").to(torch.bfloat16),
    guidance=torch.full((B,), 30.0, device="cuda"),
    return_dict=False,
)
x = torch.randn(B, L, 384, device="cuda", dtype=torch.bfloat16)
with torch.no_grad():
    v_ref, a_ref = ref(hidden_states=x, **kw)
    for mode in ("bf16", "fp8"):
        G = low.StreamedGenerator(low.build_transformer(tmp, ckpt_path, mode, RANK, RANK, "cuda")).eval()
        v, a = G(hidden_states=x, **kw)
        rel = lambda u, w: ((u.float() - w.float()).norm() / w.float().norm()).item()  # noqa: E731
        print(f"{mode}: shapes {tuple(v.shape)} {tuple(a.shape)}  rel err v={rel(v, v_ref):.2e} alpha={rel(a, a_ref):.2e}")
        assert v.shape == v_ref.shape and a.shape == a_ref.shape
        # every block weight must still be on the CPU
        cpu_only = all(m.weight_cpu.device.type == "cpu" for m in G.modules() if isinstance(m, low.StreamedLinear))
        print(f"  block weights on CPU: {cpu_only}")
        n_lora = sum(isinstance(m, low.StreamedLinear) and m.lora_A is not None for m in G.modules())
        print(f"  LoRA modules: {n_lora}")
