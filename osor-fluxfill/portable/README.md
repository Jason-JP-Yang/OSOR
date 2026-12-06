# OSOR-FLUX portable runtime (`portable/`)

`osor.exe` runs OSOR-FLUX Phase II object removal on any Windows x64 PC without Python,
PyTorch or CUDA. It is built on the [ggml](https://github.com/ggml-org/ggml) C API and
loads its compute backends at start-up:

* **Vulkan** for NVIDIA, AMD and Intel GPUs (the Vulkan driver ships with the normal
  graphics driver), picked automatically when a GPU is present;
* **CPU** otherwise, using the best of 14 ggml CPU builds for the processor
  (SSE4.2 up to AVX-512 / AVX-VNNI).

The pipeline is the same as `fast/osor_fast.py`: Pillow-compatible resize, VAE encode,
one FLUX.1 Fill forward pass at t = 400 with the OSOR Phase II 68-channel head and
unmerged fp32 LoRA, latent composite with the predicted alpha, VAE decode, resize back.
The weights are the same fp8 e4m3 row-scaled values as the CUDA runtime, streamed from
disk block by block (about 3 GB of RAM and 4 GB of VRAM are enough).

## Files

| File | Purpose |
|---|---|
| `src/main.cpp` | Entry point: options, device choice, weight streaming (reader threads -> host ring -> uploader thread -> ring of GPU slots), VAE encode / DiT / decode, Pillow-compatible output, timeline log. |
| `src/flux.cpp`, `flux.h` | FLUX transformer as ggml graphs (head-in, double block, single block, head-out), op for op as `fast/flux_lean.py`; fp8 linears + fp32 LoRA, RoPE from fp64 tables, flash attention. |
| `src/vae.cpp`, `vae.h` | FLUX VAE encoder / decoder graphs, as `fast/vae_lean.py`; chunked single-head attention in the mid block. |
| `src/weights.cpp`, `weights.h` | GGUF index (tensors grouped into head + 57 block units) and the multi-threaded unbuffered reader with a recycled host ring. |
| `src/image_io.cpp`, `image_io.h` | PNG/JPEG/... load and PNG save through Windows Imaging Component; bit-exact ports of Pillow's BICUBIC / BILINEAR / NEAREST resize, `convert("L")` and `Image.composite`. |
| `src/common.cpp`, `common.h` | Timing (seconds since process creation), logging, errors, debug dumps. |
| `CMakeLists.txt` | Builds `osor.exe` against the ggml headers and import libraries. |
| `build.ps1` | MSVC environment, import libraries generated from the prebuilt ggml DLLs, CMake + Ninja build, assembles `dist/osor-portable/`. |
| `tools/convert_gguf.py` | One-time conversion of `pretrained_weights/osor-flux-phase2-fp8.osorpack` to `pretrained_weights/osor-flux-phase2-f8.gguf` (12.2 GiB, numpy only, ~20 s). |
| `tools/ref_dump.py` | Runs the CUDA torch runtime and saves its noise and intermediate tensors (`noise.bin`, `moments.bin`, ..., `decoded.bin`). |
| `tools/compare.py` | Compares an `osor.exe --dump` run with `ref_dump.py`: relative error per tensor, PSNR / max difference of result and alpha. |

## Build (developer machine only)

Needs Visual Studio Build Tools (C++), CMake and Ninja, plus two downloads into
`portable/third_party/` (git-ignored): the ggml headers of a llama.cpp release tag
(sparse checkout of `ggml/`) and the same release's `llama-<tag>-bin-win-vulkan-x64.zip`
extracted to `third_party/llama-vulkan-bin/`. Tested with release `b13024`.

```powershell
.\build.ps1
```

```powershell
..\.venv\Scripts\python.exe portable\tools\convert_gguf.py
```

## Use

Copy `dist/osor-portable/` (osor.exe + DLLs, ~70 MB) and the `.gguf` file to any
Windows x64 PC. Put the `.gguf` next to `osor.exe` or pass `--model`.

```powershell
.\osor.exe -i image.png -m mask.png -o out --save_alpha
```

`--list-devices` shows what ggml found; `--device cpu|Vulkan0|<index>` overrides the
automatic choice; `--threads`, `--slots`, `--host_ring_gb`, `--io_threads`, `--paste_back`,
`-t`, `-g`, `--seed` as in `fast/osor_fast.py`. Debug: `--noise FILE` (use the CUDA run's
noise from `ref_dump.py`), `--dump DIR`, `--profile`.

The default noise comes from a seeded mt19937 generator that reproduces `torch.randn`
on the CPU, so a given seed gives the same result on every machine. It is not the
CUDA runtime's noise (that depends on the GPU model), so a default run differs from
`fast/osor_fast.py` in the removed region; with `--noise` the two runs start from
identical noise.

## Measured (image-case01, RTX 4060 Laptop GPU / i7-14650HX)

| | CUDA runtime (`fast/`, v3) | Portable (`osor.exe`, Vulkan) | Portable (`osor.exe`, CPU) |
|---|---|---|---|
| Launch to exit | 6.25 s | 6.15 s | 113.40 s |
| Start-up before inference | 1.60 s | 0.42 s | 0.77 s |
| VAE encode | 0.56 s | 1.17 s (DiT set-up and first block uploads overlap) | 9.64 s |
| DiT (57 blocks) | 3.43 s | 3.45 s | 89.61 s (1.57 s per block) |
| VAE decode | 0.35 s | 0.99 s | 13.15 s |
| Process RAM peak (working set) | 4.1 GB | 4.1 GB | 4.4 GB |
| VRAM peak (process) | 5.85 GB | 3.71 GB | none |
| Result vs CUDA output (same noise) | reference | PSNR 47.1 dB, alpha PSNR 48.3 dB | not run with the CUDA noise; vs Vulkan with the same default noise: PSNR 50.8 dB, alpha 59.7 dB |

The CPU run used the defaults (`--device cpu`, 16 threads = the physical cores, 8
performance + 8 efficiency; `--cpu_matmul f16`, ggml-cpu-alderlake). It is
compute-bound: about 16 cores stay busy, the weights finish streaming at 67 s and the
blocks wait only 0.12 s for them in total, so a block costs ~0.74 TFLOP at ~0.47 TFLOPS.
Resource usage over time: `outputs/example_case01/perf_portable_cpu/resource_usage.png`.

The very first run on a machine (or after a driver update) compiles the Vulkan
pipelines: about 20 s extra once, after that the driver's shader cache is used. The
first launch of a newly built `osor.exe` can also wait a few seconds for antivirus
scanning.

Not yet verified: AMD / Intel GPUs (no such hardware here).
