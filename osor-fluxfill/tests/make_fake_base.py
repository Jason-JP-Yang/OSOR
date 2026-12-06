"""Helper for tests/: write a tiny random FLUX Fill base (transformer, VAE, scheduler), a prompt embedding,
an OSOR-style Phase II checkpoint and one example input pair into <root>.

Usage: python tests/make_fake_base.py <root>
"""
import os, sys, shutil, torch
from diffusers import FluxTransformer2DModel, AutoencoderKL, FlowMatchEulerDiscreteScheduler
root = sys.argv[1]; torch.manual_seed(0)
FluxTransformer2DModel(patch_size=1, in_channels=384, out_channels=64, num_layers=2, num_single_layers=3,
    attention_head_dim=16, num_attention_heads=2, joint_attention_dim=64, pooled_projection_dim=32,
    guidance_embeds=True, axes_dims_rope=(4, 6, 6)).save_pretrained(f"{root}/base/transformer")
AutoencoderKL(down_block_types=("DownEncoderBlock2D",)*4, up_block_types=("UpDecoderBlock2D",)*4,
    block_out_channels=(8,8,8,8), layers_per_block=1, latent_channels=16, norm_num_groups=4,
    shift_factor=0.1159, scaling_factor=0.3611).save_pretrained(f"{root}/base/vae")
FlowMatchEulerDiscreteScheduler(shift=3.0).save_pretrained(f"{root}/base/scheduler")
torch.save({"prompt": "x", "prompt_embeds": torch.randn(1, 512, 64), "pooled_prompt_embeds": torch.randn(1, 32),
            "text_ids": torch.zeros(512, 3)}, f"{root}/prompt.pt")
# fake phase2 ckpt via reference generator
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # osor-fluxfill/
from src.models.generator_enhance import FluxGeneratorEnhance
G = FluxGeneratorEnhance(f"{root}/base", lora_rank=64, lora_modules=["attn.to_q","attn.to_k","attn.to_v","attn.to_out.0","ff.net.0.proj","ff.net.2","proj_mlp","single_transformer_blocks.*.proj_out"])
sd = G.state_dict(); torch.save({k: v for k, v in sd.items() if "lora_" in k or k.startswith("transformer.base_model.model.proj_out.")}, f"{root}/phase2.pth")
src = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "assets", "example")
for sub, name in (("imgs", "image-case01.png"), ("masks", "image-case01-mask.png")):
    os.makedirs(f"{root}/in/{sub}", exist_ok=True)
    shutil.copy(f"{src}/{name}", f"{root}/in/{sub}/image-case01.png")
