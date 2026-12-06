"""Where do inference time and RAM go? Builds the low-VRAM engine and times each stage."""
import os
import sys
import time
from types import SimpleNamespace

import psutil
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # osor-fluxfill/
sys.path.insert(0, os.path.join(REPO, "scripts"))
os.chdir(REPO)
import inference_enhance_lowvram as low  # noqa: E402

p = psutil.Process()
priv = lambda: p.memory_info().private / 2**30  # noqa: E731
print(f"after imports: private {priv():.2f} GB")
torch.zeros(1, device="cuda")
print(f"after CUDA init: private {priv():.2f} GB")

args = SimpleNamespace(base_path="pretrained_weights/flux-fill-dev", weight_path="weights/fluxfill_phase2.pth",
                       prompt_embeds_path="pretrained_weights/fixed_prompt_embeds.pt", lora_rank=64, lora_alpha=64,
                       t=400, g=30.0, weights="fp8", vae_tiling=False)
eng = low.build_engine(args)
lin = [m for m in eng.G.modules() if isinstance(m, low.StreamedLinear)]
w_bytes = sum(m.weight_cpu.numel() * m.weight_cpu.element_size() for m in lin)
print(f"engine built: private {priv():.2f} GB, fp8 block weights {w_bytes / 2**30:.2f} GB in {len(lin)} tensors")
print(f"GPU allocated {torch.cuda.memory_allocated() / 2**30:.2f} GB "
      f"(LoRA fp32 {sum(m.lora_A.numel() + m.lora_B.numel() for m in lin if m.lora_A is not None) * 4 / 2**30:.2f} GB)")

# Pure host->device bandwidth for pageable memory, same as the per-layer copies
x = torch.empty(1 << 30, dtype=torch.uint8)
x.fill_(1)
torch.cuda.synchronize()
t0 = time.time()
for _ in range(3):
    y = x.to("cuda")
torch.cuda.synchronize()
bw = 3 / (time.time() - t0)
del x, y
print(f"pageable H2D bandwidth: {bw:.2f} GB/s -> {w_bytes / 2**30 / bw:.2f} s for the fp8 weights")

# Stage timers around the reference infer()
timers = {}


def timed(name, fn):
    def wrap(*a, **k):
        torch.cuda.synchronize()
        t = time.time()
        r = fn(*a, **k)
        torch.cuda.synchronize()
        timers[name] = timers.get(name, 0) + time.time() - t
        return r
    return wrap


eng.vae.encode = timed("vae_encode", eng.vae.encode)
eng.vae.decode = timed("vae_decode", eng.vae.decode)
g_forward = eng.G.forward
eng.G.forward = timed("dit_forward", g_forward)

image = Image.open("../assets/example/image-case01.png").convert("RGB")
mask = Image.open("../assets/example/image-case01-mask.png").convert("L")
w, h = low.ref._calculate_resize_dimensions(image.width, image.height)
img_t = to_tensor(image.resize((w, h), Image.BICUBIC)).unsqueeze(0).cuda()
msk_t = to_tensor(mask.resize((w, h), Image.NEAREST)).unsqueeze(0).cuda()
for run in ("cold", "warm"):
    timers.clear()
    torch.manual_seed(42)
    torch.cuda.synchronize()
    t = time.time()
    eng.infer(img_t, msk_t, return_type="pil")
    torch.cuda.synchronize()
    total = time.time() - t
    rest = total - sum(timers.values())
    print(f"{run}: total {total:.2f}s | " + " | ".join(f"{k} {v:.2f}s" for k, v in timers.items())
          + f" | other {rest:.2f}s | private {priv():.2f} GB")
