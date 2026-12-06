#!/usr/bin/env python3
"""
OSOR-FLUX Phase II inference for 8 GB GPUs.

Same computation as inference_enhance.py: this script reuses
FluxInferenceEnhance.infer() unchanged and only builds the generator
differently, because the FLUX Fill transformer (12B params, 24 GB in bf16)
does not fit in 8 GB of VRAM.

  * Every nn.Linear inside the 57 DiT blocks keeps its weight in CPU RAM and
    copies it to the GPU when it runs. OSOR is a one-step model, so this costs
    one pass over the weights per image.
  * --weights fp8 (default) stores those weights as float8_e4m3fn with a
    per-output-row scale (about 12 GB RAM). --weights bf16 keeps the original
    bf16 values (about 24 GB RAM) and matches the reference script exactly.
  * The OSOR Phase II LoRA (rank 64, kept unmerged, fp32 like PEFT), the 68-channel
    proj_out (64 velocity + 4 alpha) and all small layers stay on the GPU.

Speed-ups that leave the numbers unchanged:
  * fp8 weight cache: the first fp8 run saves the quantized base weights to
    <base>-fp8-rowwise.safetensors (about 11 GB). Later runs read that file in
    one sequential pass instead of reading and quantizing the 24 GB base model.
    The cache holds exactly the bytes the quantizer produces.
  * Prefetch: a background thread copies the next DiT blocks' weights to the
    GPU on a side CUDA stream while the current block computes.
  * In-place fp8 dequantization (same fp32 multiply, one temporary fewer).
"""

import argparse
import glob
import itertools
import json
import os
import struct
import sys
import threading
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from diffusers import FluxTransformer2DModel
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from torchvision.transforms.functional import to_tensor

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
import inference_enhance as ref  # noqa: E402  (reference implementation)

FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max  # 448
BF16 = torch.bfloat16
CKPT_PREFIX = "transformer.base_model.model."  # PEFT-wrapped key prefix in the .pth
IMG_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")
CACHE_FORMAT = "osor-flux-fp8-rowwise-v1"
ST_DTYPES = {"F8_E4M3": FP8, "BF16": BF16, "F32": torch.float32, "F16": torch.float16}


class StreamedLinear(nn.Module):
    """nn.Linear whose weight stays on the CPU and is copied to the input's device per call.

    The CPU weight is a plain attribute, so Module.to() leaves it where it is;
    bias, fp8 scale and LoRA factors are buffers and move with the module.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_cpu = None
        self.weight_gpu = None  # set by BlockPrefetcher while this block runs
        self.lora_scaling = 1.0
        self.register_buffer("bias", None)
        self.register_buffer("scale", None)
        self.register_buffer("lora_A", None)
        self.register_buffer("lora_B", None)

    @torch.no_grad()
    def set_weight(self, w: torch.Tensor, mode: str, work_device: str) -> None:
        if mode == "fp8":
            wf = w.to(work_device, torch.float32)
            scale = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / FP8_MAX
            self.weight_cpu = (wf / scale).to(FP8).cpu()
            self.scale = scale.cpu()
        else:
            self.weight_cpu = w.to(BF16, copy=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_gpu if self.weight_gpu is not None else self.weight_cpu.to(x.device, non_blocking=True)
        if self.scale is not None:
            w = w.float().mul_(self.scale).to(x.dtype)  # same fp32 product as (w.float() * scale)
        elif w.dtype != x.dtype:
            w = w.to(x.dtype)
        y = F.linear(x, w, self.bias)
        if self.lora_A is not None:
            # Same as PEFT LoRA forward: base(x) + B(A(x)) * alpha / r, adapter in fp32
            # (PEFT's autocast_adapter_dtype upcasts bf16 adapters), result back in x.dtype.
            xa = x.to(self.lora_A.dtype)
            y = (y + F.linear(F.linear(xa, self.lora_A), self.lora_B) * self.lora_scaling).to(x.dtype)
        return y

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, lora={self.lora_A is not None}"


class BlockPrefetcher:
    """Copies upcoming DiT blocks' weights to the GPU while the current block computes.

    A background thread issues the host-to-device copies on a side stream, at most
    `depth` blocks ahead. Each block waits for its copy event in a forward pre-hook
    and drops its GPU weights in a forward hook.
    """

    def __init__(self, blocks, depth: int = 2):
        self.units = [[m for m in b.modules() if isinstance(m, StreamedLinear)] for b in blocks]
        self.depth = depth
        self.stream = torch.cuda.Stream()
        self.thread = None
        for i, b in enumerate(blocks):
            b.register_forward_pre_hook(lambda mod, args, i=i: self._acquire(i))
            b.register_forward_hook(lambda mod, args, out, i=i: self._release(i))

    def start(self):
        n = len(self.units)
        self.ready = [threading.Event() for _ in range(n)]
        self.events = [None] * n
        self.slots = threading.Semaphore(self.depth + 1)
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            for i, unit in enumerate(self.units):
                self.slots.acquire()
                with torch.cuda.stream(self.stream):
                    for m in unit:
                        m.weight_gpu = m.weight_cpu.to("cuda", non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(self.stream)
                self.events[i] = ev
                self.ready[i].set()
        except BaseException as e:  # surface in the main thread
            self.error = e
            for r in self.ready:
                r.set()

    def _acquire(self, i):
        if self.thread is None:
            return
        self.ready[i].wait()
        if self.error is not None:
            raise self.error
        cur = torch.cuda.current_stream()
        cur.wait_event(self.events[i])
        for m in self.units[i]:
            m.weight_gpu.record_stream(cur)  # allocator must not reuse it before `cur` is done

    def _release(self, i):
        if self.thread is None:
            return
        for m in self.units[i]:
            m.weight_gpu = None
        self.slots.release()

    def stop(self, wait: bool):
        if self.thread is not None and wait:
            self.thread.join()
        self.thread = None


class StreamedGenerator(nn.Module):
    """Drop-in for FluxGeneratorEnhance: returns (v_pred, alpha_logits)."""

    def __init__(self, transformer: nn.Module, prefetch_depth: int = 2):
        super().__init__()
        self.transformer = transformer
        blocks = list(transformer.transformer_blocks) + list(transformer.single_transformer_blocks)
        self.prefetcher = BlockPrefetcher(blocks, prefetch_depth) if prefetch_depth > 0 else None

    def forward(self, hidden_states, **kwargs):
        if self.prefetcher is None:
            out = self.transformer(hidden_states=hidden_states, **kwargs)[0]
            return out[..., :64], out[..., 64:]
        self.prefetcher.start()
        ok = False
        try:
            out = self.transformer(hidden_states=hidden_states, **kwargs)[0]
            ok = True
        finally:
            self.prefetcher.stop(wait=ok)
        return out[..., :64], out[..., 64:]


def _source_signature(base_path: str) -> str:
    return json.dumps([[os.path.basename(s), os.path.getsize(s)] for s in _transformer_shards(base_path)])


def default_cache_path(base_path: str) -> str:
    return os.path.normpath(base_path) + "-fp8-rowwise.safetensors"


def save_weight_cache(path, tr, streamed, base_path):
    tensors = {}
    for name, m in streamed.items():
        tensors[f"{name}.weight"] = m.weight_cpu
        tensors[f"{name}.weight_scale"] = m.scale
        if m.bias is not None:
            tensors[f"{name}.bias"] = m.bias
    prefixes = tuple(n + "." for n in streamed)
    for key, p in itertools.chain(tr.named_parameters(), tr.named_buffers()):
        if key.startswith("proj_out.") or key.startswith(prefixes) or p.is_meta:
            continue
        tensors[key] = p.detach()
    tmp = path + ".tmp"
    save_file(tensors, tmp, metadata={"format": CACHE_FORMAT, "source": _source_signature(base_path)})
    os.replace(tmp, path)


def load_weight_cache(path, base_path):
    """Read a safetensors cache in one sequential pass into a single CPU buffer.

    Plain reads (no memory mapping) avoid the Windows copy-on-write commit charge,
    and every tensor is a view into that one buffer.
    """
    with open(path, "rb", buffering=0) as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        meta = header.pop("__metadata__", None) or {}
        if meta.get("format") != CACHE_FORMAT or meta.get("source") != _source_signature(base_path):
            return None
        size = max(v["data_offsets"][1] for v in header.values())
        buf = torch.empty(size, dtype=torch.uint8)
        mv = memoryview(buf.numpy())
        off, chunk = 0, 64 << 20
        while off < size:
            r = f.readinto(mv[off:off + chunk])
            if not r:
                raise IOError(f"Truncated weight cache {path}")
            off += r
    out = {}
    for k, v in header.items():
        a, b = v["data_offsets"]
        out[k] = buf[a:b].view(ST_DTYPES[v["dtype"]]).view(v["shape"])
    return out


def _transformer_shards(base_path: str):
    tdir = os.path.join(base_path, "transformer")
    index = os.path.join(tdir, "diffusion_pytorch_model.safetensors.index.json")
    if os.path.exists(index):
        with open(index, "r", encoding="utf-8") as f:
            names = sorted(set(json.load(f)["weight_map"].values()))
        return [os.path.join(tdir, n) for n in names]
    shards = sorted(glob.glob(os.path.join(tdir, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No transformer safetensors found in {tdir}")
    return shards


def build_transformer(base_path, weight_path, mode, lora_rank, lora_alpha, device, cache_path=None):
    cfg = FluxTransformer2DModel.load_config(base_path, subfolder="transformer")
    with init_empty_weights():
        tr = FluxTransformer2DModel.from_config(cfg)
        # 64 velocity channels + 4 alpha channels, as in FluxGeneratorEnhance.
        tr.proj_out = nn.Linear(tr.inner_dim, 68, bias=True)

    streamed = {}
    for prefix in ("transformer_blocks", "single_transformer_blocks"):
        for i, blk in enumerate(getattr(tr, prefix)):
            for name, mod in list(blk.named_modules()):
                if isinstance(mod, nn.Linear):
                    parent_name, _, child = name.rpartition(".")
                    parent = blk.get_submodule(parent_name) if parent_name else blk
                    new = StreamedLinear(mod.in_features, mod.out_features)
                    setattr(parent, child, new)
                    streamed[f"{prefix}.{i}.{name}"] = new

    use_cache = mode == "fp8" and bool(cache_path)
    cache = None
    if use_cache and os.path.exists(cache_path):
        t0 = time.time()
        print(f"  reading fp8 weight cache {cache_path}")
        cache = load_weight_cache(cache_path, base_path)
        if cache is None:
            print("  weight cache does not match the base model; rebuilding it")
        else:
            for name, m in streamed.items():
                m.weight_cpu = cache.pop(f"{name}.weight")
                m.scale = cache.pop(f"{name}.weight_scale")
                m.bias = cache.pop(f"{name}.bias", None)
            for key, t in cache.items():
                set_module_tensor_to_device(tr, key, "cpu", value=t, dtype=BF16)
            size = os.path.getsize(cache_path) / 2**30
            print(f"  base weights loaded from cache in {time.time() - t0:.1f}s ({size:.2f} GB)")

    # Tensors from safe_open are views into a copy-on-write file mapping; on Windows
    # any live view keeps the whole shard (up to 10 GB) charged to the process.
    # Everything kept from a shard is therefore copied (copy=True) or moved to GPU.
    work_device = device if torch.cuda.is_available() else "cpu"
    shards = _transformer_shards(base_path) if cache is None else []
    t0 = time.time()
    for si, shard in enumerate(shards):
        print(f"  [{si + 1}/{len(shards)}] {os.path.basename(shard)} -> {mode}")
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith("proj_out."):
                    continue  # replaced by the Phase II 68-channel head
                t = f.get_tensor(key)
                mod_name, _, pname = key.rpartition(".")
                if mod_name in streamed:
                    m = streamed[mod_name]
                    if pname == "weight":
                        m.set_weight(t, mode, work_device)
                    elif pname == "bias":
                        m.bias = t.to(BF16, copy=True)
                    else:
                        raise KeyError(f"Unexpected tensor {key}")
                else:
                    set_module_tensor_to_device(tr, key, "cpu", value=t.to(BF16, copy=True), dtype=BF16)
                del t
    if shards:
        print(f"  base weights loaded in {time.time() - t0:.1f}s")
        if use_cache:
            t0 = time.time()
            save_weight_cache(cache_path, tr, streamed, base_path)
            print(f"  fp8 weight cache written to {cache_path} in {time.time() - t0:.1f}s")

    print(f"Loading OSOR weights from {weight_path}...")
    sd = torch.load(weight_path, map_location="cpu", weights_only=True)
    lora_parts = {}
    for key, t in sd.items():
        if not key.startswith(CKPT_PREFIX):
            raise KeyError(f"Unexpected checkpoint key {key}")
        k = key[len(CKPT_PREFIX):]
        if ".lora_A." in k or ".lora_B." in k:
            mod_name, rest = k.split(".lora_", 1)
            which = rest[0]  # 'A' or 'B'
            if mod_name not in streamed:
                raise KeyError(f"LoRA target {mod_name} is not a DiT-block Linear")
            setattr(streamed[mod_name], f"lora_{which}", t.to(torch.float32))
            streamed[mod_name].lora_scaling = lora_alpha / lora_rank
            lora_parts.setdefault(mod_name, set()).add(which)
        else:
            set_module_tensor_to_device(tr, k, "cpu", value=t, dtype=BF16)
    del sd

    incomplete = [n for n, p in lora_parts.items() if p != {"A", "B"}]
    no_weight = [n for n, m in streamed.items() if m.weight_cpu is None]
    on_meta = [n for n, p in list(tr.named_parameters()) + list(tr.named_buffers()) if p.is_meta]
    if incomplete or no_weight or on_meta:
        raise RuntimeError(
            f"Incomplete load: lora={incomplete[:5]} weights={no_weight[:5]} meta={on_meta[:5]}"
        )
    print(f"  LoRA modules: {len(lora_parts)}, streamed linears: {len(streamed)}")

    tr = tr.to(device)  # moves small params, biases, scales and LoRA; block weights stay on CPU
    tr.eval().requires_grad_(False)
    return tr


def build_engine(args):
    eng = ref.FluxInferenceEnhance.__new__(ref.FluxInferenceEnhance)
    eng.base_model_path = args.base_path
    eng.weight_path = args.weight_path
    eng.prompt_embeds_path = args.prompt_embeds_path
    eng.lora_modules = None
    eng.lora_rank = args.lora_rank
    eng.model_t = args.t
    eng.guidance_scale = args.g
    eng.device = "cuda"
    eng.weight_dtype = BF16

    eng._init_vae()
    eng._init_scheduler()
    print(f"Building streamed FLUX Fill transformer (weights: {args.weights})...")
    cache_path = None if args.no_weight_cache else (args.weight_cache or default_cache_path(args.base_path))
    eng.G = StreamedGenerator(
        build_transformer(args.base_path, args.weight_path, args.weights, args.lora_rank, args.lora_alpha,
                          eng.device, cache_path),
        prefetch_depth=args.prefetch_depth,
    ).eval()
    eng._init_prompt_embedder()
    if args.vae_tiling:
        eng.vae.enable_tiling()
    return eng


def _collect_pairs(input_path, mask_path):
    if os.path.isfile(input_path):
        return [(input_path, mask_path)]
    imgs = sorted(p for p in glob.glob(os.path.join(input_path, "*")) if p.endswith(IMG_EXTS))
    masks = {
        os.path.splitext(os.path.basename(p))[0]: p
        for p in glob.glob(os.path.join(mask_path, "*"))
        if p.endswith(IMG_EXTS)
    }
    pairs = []
    for img in imgs:
        stem = os.path.splitext(os.path.basename(img))[0]
        if stem in masks:
            pairs.append((img, masks[stem]))
        else:
            print(f"Skipping {stem} (no matching mask found)")
    return pairs


def main():
    parser = argparse.ArgumentParser(description="OSOR-FLUX Phase II inference (low VRAM)")
    parser.add_argument("-i", "--input_path", default="./inputs/imgs")
    parser.add_argument("-m", "--mask_path", default="./inputs/masks")
    parser.add_argument("-o", "--output_path", default="outputs/phase2_lowvram")
    parser.add_argument("-b", "--base_path", required=True, help="FLUX.1-Fill-dev (diffusers layout)")
    parser.add_argument("-w", "--weight_path", required=True, help="fluxfill_phase2.pth")
    parser.add_argument("-p", "--prompt_embeds_path", required=True)
    parser.add_argument("-t", "--t", type=int, default=400)
    parser.add_argument("-g", "--g", type=float, default=30.0)
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--lora_alpha", type=float, default=64)
    parser.add_argument("--weights", choices=["fp8", "bf16"], default="fp8",
                        help="CPU storage of DiT block weights: fp8 (~12 GB RAM) or bf16 (~24 GB RAM, exact)")
    parser.add_argument("--weight_cache", default=None,
                        help="fp8 weight cache file (default: <base_path>-fp8-rowwise.safetensors); built on first use")
    parser.add_argument("--no_weight_cache", action="store_true", help="Always read and quantize the base model")
    parser.add_argument("--cache_only", action="store_true", help="Build or check the fp8 weight cache, then exit")
    parser.add_argument("--prefetch_depth", type=int, default=2,
                        help="DiT blocks copied to the GPU ahead of the running one (0 = no prefetch)")
    parser.add_argument("--max_length", type=int, default=ref.MAX_LENGTH, help="Long-edge cap before 16-alignment")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--paste_back", action="store_true", help="Composite onto the original using alpha")
    parser.add_argument("--save_alpha", action="store_true", help="Also save predicted alpha to <out>/alpha")
    parser.add_argument("--vae_tiling", action="store_true", help="Tiled VAE decode if decode runs out of VRAM")
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    if args.cache_only:
        build_engine(args)
        return

    pairs = _collect_pairs(args.input_path, args.mask_path)
    if not pairs:
        print("No valid image-mask pairs found.")
        return
    os.makedirs(args.output_path, exist_ok=True)
    if args.save_alpha:
        os.makedirs(os.path.join(args.output_path, "alpha"), exist_ok=True)
    print(f"Found {len(pairs)} images to process.")

    t_load = time.time()
    model = build_engine(args)
    print(f"Model ready in {time.time() - t_load:.1f}s")

    times = []
    for i, (img_path, mask_path) in enumerate(pairs):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        out_file = os.path.join(args.output_path, f"{stem}.png")
        if args.skip_existing and os.path.exists(out_file):
            print(f"[{i + 1}/{len(pairs)}] {stem}: exists, skipped")
            continue

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        new_w, new_h = ref._calculate_resize_dimensions(image.width, image.height, args.max_length)
        image_t = to_tensor(image.resize((new_w, new_h), Image.BICUBIC)).unsqueeze(0).to(model.device)
        mask_t = to_tensor(mask.resize((new_w, new_h), Image.NEAREST)).unsqueeze(0).to(model.device)

        torch.manual_seed(args.seed)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        res_pils, alpha_pils = model.infer(image_t, mask_t, return_type="pil")
        torch.cuda.synchronize()
        dt = time.time() - t0
        times.append(dt)

        res_pil = res_pils[0].resize(image.size, Image.BICUBIC)
        alpha_pil = alpha_pils[0].resize(image.size, Image.BILINEAR)
        if args.paste_back:
            res_pil = Image.composite(res_pil, image, alpha_pil)
        res_pil.save(out_file)
        if args.save_alpha:
            alpha_pil.save(os.path.join(args.output_path, "alpha", f"{stem}.png"))

        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"[{i + 1}/{len(pairs)}] {stem} {image.width}x{image.height} -> {new_w}x{new_h}: "
              f"{dt:.2f}s, peak VRAM {peak:.2f} GB", flush=True)

    print(f"\nAll results saved in {args.output_path}")
    if times:
        print(f"Average Inference Time: {sum(times) / len(times):.4f}s")


if __name__ == "__main__":
    main()
