# OSOR-FLUX-Fill

FLUX.1 Fill [dev] implementation of OSOR: a rank-64 LoRA on the 12B FLUX Fill
transformer, trained in two phases (Phase I hard-blend one-step removal, Phase II
alpha head + adaptive latent blending). Inference is a **single** transformer forward
pass at t = 400 followed by a latent composite with the predicted alpha.

Besides the original training / inference code, this package contains three
inference runtimes for machines without a 24 GB+ GPU, down to an 8 GB laptop GPU and
PCs without CUDA, plus the tools used to measure them.

| Runtime | Entry point | Runs on | image-case01, 8 GB laptop GPU | Output |
|---|---|---|---|---|
| Original | `scripts/inference_enhance.py` | NVIDIA GPU with about 28 GB or more of VRAM | fails: CUDA out of memory | bf16 reference |
| Low-VRAM (baseline) | `scripts/inference_enhance_lowvram.py` | NVIDIA GPU, 8 GB is enough | 22.3 s launch to exit | fp8 block weights |
| Fast | `fast/osor_fast.py` | NVIDIA GPU, 8 GB is enough | 6.25 s | identical to the baseline |
| Portable | `portable/osor.exe` | any Windows x64 PC: NVIDIA / AMD / Intel GPU (Vulkan) or CPU | 6.15 s (Vulkan), 113.4 s (CPU only) | PSNR 47.1 dB vs the baseline |

## Contents

```text
configs/            phase1.yaml (hard-blend removal), phase2.yaml (alpha-aware refinement)
scripts/
├── train.py, train.sh             training (Phase I / II)
├── cache_prompts.py               fixed prompt embedding (full pipeline on the GPU)
├── cache_prompts_lowvram.py       same embedding with only the text encoders loaded
├── inference.py                   Phase I inference
├── inference_enhance.py           Phase II inference (original, bf16 on the GPU)
└── inference_enhance_lowvram.py   Phase II inference for 8 GB GPUs (fp8, streamed blocks)
src/                model, data and training code
fast/               fast CUDA runtime without diffusers (see fast/README.md)
portable/           osor.exe, Python-free runtime on ggml (see portable/README.md)
tests/              equivalence checks of the low-VRAM / fast / VAE code (see tests/README.md)
tools/perf/         20 Hz resource monitor and report figures (see tools/perf/README.md)
outputs/example_case01/   committed results and measurements for assets/example/image-case01
```

## Setup

Install the shared OSOR environment from the repository root:

```bash
pip install -r ../requirements.txt
```

FLUX.1 Fill [dev] is a gated model: accept its licence on Hugging Face, log in with
`hf auth login`, then download it next to the OSOR weights:

```bash
hf download black-forest-labs/FLUX.1-Fill-dev --local-dir pretrained_weights/flux-fill-dev
```

Released OSOR-FLUX-Fill checkpoints are hosted at
[QinmingZhou/OSOR](https://huggingface.co/QinmingZhou/OSOR):

```bash
cd ..
hf download QinmingZhou/OSOR --include "osor-fluxfill/weights/*.pth" --local-dir .
cd osor-fluxfill
```

This creates `weights/fluxfill_phase1.pth` and `weights/fluxfill_phase2.pth`.

Point `model.flux_base` in `configs/phase1.yaml` / `configs/phase2.yaml` at the base
model (and, for training, the OpenCLIP checkpoint and CORNE-style data lists), then
create the fixed prompt embedding once. `cache_prompts.py` loads the whole pipeline on
the GPU; on GPUs with less than 24 GB use the low-VRAM variant, which loads only the
text encoders and offloads them layer by layer:

```bash
python scripts/cache_prompts.py --config configs/phase2.yaml
python scripts/cache_prompts_lowvram.py --config configs/phase2.yaml
```

Both write `pretrained_weights/fixed_prompt_embeds.pt`.

## Training

```bash
bash scripts/train.sh 1
bash scripts/train.sh 2
```

`scripts/train.sh` creates the prompt embedding if it is missing.

## Inference

All runtimes take an image and a binary mask, resize so the long side is at most 1024
and both sides are multiples of 16, and write the result at the input size. As in the
paper, paste-back is off by default: the direct OSOR output gives better effect-aware
removal. Add `--paste_back` to composite the predicted region onto the original image.

### Original: `scripts/inference_enhance.py`

Loads the bf16 transformer (24 GB), VAE and LoRA onto the GPU, so it needs about 28 GB
of GPU memory (for example 32 / 40 / 80 GB GPUs).

```bash
python scripts/inference_enhance.py \
  -b pretrained_weights/flux-fill-dev \
  -w weights/fluxfill_phase2.pth \
  -p pretrained_weights/fixed_prompt_embeds.pt \
  -i inputs/imgs -m inputs/masks -o outputs
```

### Low-VRAM baseline: `scripts/inference_enhance_lowvram.py`

Same diffusers pipeline and options. Block linears are quantized to fp8 e4m3 with a
per-row fp32 scale (written once to `pretrained_weights/flux-fill-dev-fp8-rowwise.safetensors`,
then read from that cache), kept in system RAM and streamed to the GPU block by block;
the LoRA stays unmerged in fp32. Peak VRAM ~6 GB, process RAM ~13 GB.

```bash
python scripts/inference_enhance_lowvram.py \
  -b pretrained_weights/flux-fill-dev \
  -w weights/fluxfill_phase2.pth \
  -p pretrained_weights/fixed_prompt_embeds.pt \
  -i ../assets/example/image-case01.png -m ../assets/example/image-case01-mask.png \
  -o outputs/example_case01/baseline --save_alpha
```

### Fast CUDA runtime: `fast/`

FLUX and the VAE re-implemented in plain torch (no diffusers / transformers / peft),
weights packed once into one execution-ordered file and streamed from disk with
parallel unbuffered reads. Bit-identical to the low-VRAM baseline.

```bash
python fast/build_pack.py
python fast/osor_fast.py -i ../assets/example/image-case01.png -m ../assets/example/image-case01-mask.png \
  -o outputs/example_case01/fast_v3 --save_alpha
```

### Portable runtime: `portable/osor.exe`

No Python, PyTorch or CUDA: one executable on ggml that uses a Vulkan GPU (NVIDIA, AMD,
Intel) or, without one, the CPU. Same fp8 weights, converted to GGUF:

```bash
python portable/tools/convert_gguf.py
portable/dist/osor-portable/osor.exe -i image.png -m mask.png -o out --save_alpha
```

Building `osor.exe` and copying it to another PC are described in `portable/README.md`.

## Results on the bundled example

`assets/example/image-case01.png` (634x959) with its mask, one monitored run per
runtime on an RTX 4060 Laptop GPU (8 GB), i7-14650HX, 32 GB RAM, NVMe SSD, Windows 11
(driver 580.88, torch 2.6.0+cu124). Raw numbers: `outputs/example_case01/comparison.csv`
and each run's `resource_usage_phases.csv`.

![Four runtimes compared](outputs/example_case01/comparison.png)

| Runtime | Launch to exit | Inference | Process RAM peak (working set / private) | VRAM peak (process) | Shared GPU memory peak | Result vs baseline | Alpha vs baseline |
|---|---|---|---|---|---|---|---|
| Original | 43.6 s, failed | - | 18.1 / 35.1 GB | 7.33 GB | 15.4 GB | no output | no output |
| Low-VRAM baseline | 22.31 s | 5.26 s | 13.2 / 21.2 GB | 6.02 GB | 0.1 GB | reference | reference |
| Fast (CUDA) | 6.25 s | 4.34 s | 4.1 / 11.0 GB | 5.85 GB | 3.1 GB | identical | identical |
| Portable (Vulkan) | 6.15 s | 5.61 s | 4.1 / 6.8 GB | 3.71 GB | 0.0 GB | PSNR 47.1 dB | PSNR 48.3 dB |
| Portable (CPU) | 113.40 s | 112.41 s | 4.4 / 4.5 GB | 0 GB | 0.0 GB | PSNR 42.3 dB (other noise) | PSNR 39.1 dB (other noise) |

- **Original.** Moving the bf16 transformer to the GPU fills the 8 GB of VRAM, then
  continues in *shared GPU memory*, system RAM that Windows lets the GPU use. Windows caps
  it at half of the RAM (15.9 GB here), and it is page-locked, so the page file cannot
  extend it. With 22.3 GiB allocated (8 GB + ~14.3 GB) the next 54 MiB allocation failed;
  meanwhile system RAM was full (31.7 of 31.7 GB) and the disk was paging at 100 %. The
  original runtime therefore needs a GPU that holds the whole bf16 model; more system RAM
  would raise the shared-memory cap, but the weights would then be read over PCIe.
- **Low-VRAM baseline.** Works on 8 GB; most of the 22 s is Python and diffusers start-up
  (7.5 s) and reading the 11.2 GiB fp8 cache into RAM (6.9 s).
- **Fast.** Same numbers as the baseline in a quarter of the time: no diffusers, the
  weight file is read while torch imports, and blocks are streamed from disk instead of
  being held in RAM. Its 3.1 GB of shared GPU memory is its page-locked host ring.
- **Portable.** Same speed as the fast runtime without Python. Its activations are fp32
  between operations (the CUDA runtimes use bf16), so the output is not bit-identical;
  with the same noise it differs from the baseline by PSNR 47.1 dB (mean absolute
  difference 0.57 of 255; difference image in the comparison figure). Its default noise
  comes from a seeded generator that gives the same result on every machine.
- **Portable (CPU).** The same `osor.exe` with `--device cpu` (chosen automatically when
  there is no GPU): 16 threads on the i7-14650HX's 8 performance + 8 efficiency cores,
  fp8 weights widened to fp16 for ggml's tiled GEMM. 113 s launch to exit, 18x the Vulkan
  run: VAE encode 9.6 s, DiT 89.6 s (57 blocks of about 1.57 s, ~0.47 TFLOPS effective),
  VAE decode 13.2 s. It is compute-bound: the weights finished streaming from disk at 67 s
  and the blocks waited only 0.12 s for them in total. RAM peak 4.4 GB (3 GB of it the
  weight ring), no GPU memory. It ran with the default noise, not the CUDA runs' noise, so
  the removed region differs from the baseline (PSNR 42.3 dB); against a Vulkan run with
  the same default noise it agrees at PSNR 50.8 dB (alpha 59.7 dB).

The three working runtimes use fp8 e4m3 block weights (row-scaled), which changes
transformer outputs by about 0.7 % relative to bf16 (`tests/test_streamed.py`). The bf16
original could not run on this machine, so the comparisons above are against the fp8
baseline.

Resource usage over time, 20 Hz (CPU, process and system RAM, disk, GPU engines, GPU
memory including shared memory, phases marked):

| Original (fails) | Low-VRAM baseline |
|---|---|
| ![Original](outputs/example_case01/perf_origin/resource_usage.png) | ![Baseline](outputs/example_case01/perf_baseline/resource_usage.png) |
| **Fast (CUDA)** | **Portable (Vulkan)** |
| ![Fast](outputs/example_case01/perf_fast_v3/resource_usage.png) | ![Portable](outputs/example_case01/perf_portable_vk/resource_usage.png) |
| **Portable (CPU only)** | |
| ![Portable CPU](outputs/example_case01/perf_portable_cpu/resource_usage.png) | |

Result images and alpha mattes: `outputs/example_case01/{baseline,fast_v3,portable_final,portable_cpu}/`.

To repeat a measurement (from `osor-fluxfill/`):

```bash
python tools/perf/monitor20.py outputs/example_case01/perf_baseline -- python scripts/inference_enhance_lowvram.py ...
python tools/perf/figure.py outputs/example_case01/perf_baseline outputs/example_case01/perf_baseline/resource_usage.png "subtitle"
python tools/perf/compare_runs.py outputs/example_case01
```

## Known limits

- The portable runtime on AMD / Intel GPUs has not been measured yet. On the CPU alone it
  works but is slow (113 s on a 16-core laptop CPU).
- The first Vulkan run on a machine (or after a driver update) compiles GPU pipelines
  once, about 20 s extra.
- The fast and portable runtimes process one image per launch; the original and
  low-VRAM scripts also accept folders.

See the root README for the full OSOR release overview.
