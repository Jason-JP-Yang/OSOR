#!/usr/bin/env python3
"""Low-VRAM variant of cache_prompts.py.

The original script moves the whole FluxFillPipeline (transformer + T5 + CLIP,
about 34 GB in bf16) onto the GPU. Only the text encoders are needed to build
the fixed prompt embedding, so this version skips the transformer and either
streams the text encoders through the GPU module by module (default) or runs
them on the CPU.

Output format is identical to cache_prompts.py.
"""

import argparse
import os

import torch
from diffusers import FluxFillPipeline
from omegaconf import OmegaConf
from transformers import T5TokenizerFast


def cache_prompts(config_path: str, device_mode: str) -> None:
    conf = OmegaConf.load(config_path)
    base_path = conf.model.flux_base
    output_path = conf.model.prompt_embeds_path
    fixed_prompt = conf.model.fixed_prompt
    dtype = torch.bfloat16

    print("--- Flux Fixed Prompt Caching (low VRAM) ---")
    print(f"Model Path: {base_path}")
    print(f"Prompt: '{fixed_prompt}'")
    print(f"Output: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # tokenizer_config.json sets add_prefix_space=True, which makes transformers rebuild
    # the fast T5 tokenizer from spiece.model (needs sentencepiece). tokenizer.json already
    # has that behaviour (Metaspace, prepend_scheme="always"), so load it as is.
    tokenizer_2 = T5TokenizerFast.from_pretrained(base_path, subfolder="tokenizer_2", add_prefix_space=None)
    ids = tokenizer_2(fixed_prompt).input_ids
    print(f"T5 tokens: {ids} {tokenizer_2.convert_ids_to_tokens(ids)}")

    # transformer=None: the 24 GB DiT is not needed to encode a prompt.
    pipe = FluxFillPipeline.from_pretrained(
        base_path, transformer=None, tokenizer_2=tokenizer_2, torch_dtype=dtype
    )

    if device_mode == "offload" and torch.cuda.is_available():
        pipe.enable_sequential_cpu_offload()
        device = "cuda"
    else:
        device = "cpu"
    print(f"Encoding on: {device} ({device_mode})")

    with torch.no_grad():
        prompt_embeds, pooled_prompt_embeds, text_ids = pipe.encode_prompt(
            prompt=fixed_prompt,
            prompt_2=fixed_prompt,
            device=device,
            num_images_per_prompt=1,
            max_sequence_length=512,
        )

    if text_ids.dim() == 3:
        text_ids = text_ids.squeeze(0)

    save_data = {
        "prompt": fixed_prompt,
        "prompt_embeds": prompt_embeds.detach().cpu(),
        "pooled_prompt_embeds": pooled_prompt_embeds.detach().cpu(),
        "text_ids": text_ids.detach().cpu(),
    }
    torch.save(save_data, output_path)
    print(f"Successfully saved embeddings to: {output_path}")
    print(f"Shapes: T5 {tuple(prompt_embeds.shape)}, CLIP {tuple(pooled_prompt_embeds.shape)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument(
        "--device",
        choices=["offload", "cpu"],
        default="offload",
        help="offload: stream text encoders through the GPU; cpu: run them on the CPU",
    )
    args = parser.parse_args()
    cache_prompts(args.config, args.device)
