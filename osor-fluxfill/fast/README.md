# OSOR-FLUX fast runtime (`fast/`)

Single-image OSOR-FLUX Phase II inference for 8 GB GPUs without diffusers,
transformers, peft or accelerate. The output is bit-identical to
`scripts/inference_enhance_lowvram.py` (fp8 weights) and was checked pixel for
pixel against it on `assets/example/image-case01.png`.

## Files

| File | Purpose |
|---|---|
| `osor_fast.py` | Entry point. Starts reading the weight pack before importing torch (deploy mode, -0.4 s), runs VAE encode, the 57 FLUX blocks and VAE decode without host syncs (CUDA-event timeline), frees GPU memory, saves the result and exits with `os._exit`. `--profile` prints per-block GPU busy/idle and wait times. |
| `stream_io.py` | Standard-library `RingReader`: 6 threads, unbuffered 16 MiB `ReadFile` calls into a bounded host ring (default 3 GiB, VirtualAlloc) that is recycled unit by unit (~4.5 GiB/s on the test NVMe vs ~1 GiB/s single-threaded). Safe to import before torch. |
| `streamer.py` | Pins the host ring (`cudaHostRegister`, ~0.02 s), then copies block weights into a fixed ring of GPU slots on a side CUDA stream with async DMA (~11.8 GiB/s), ahead of compute; returns host space to the reader and frees the host ring after the last block. VRAM is allocated once. |
| `flux_lean.py` | FLUX.1 Fill transformer in plain torch, op for op as diffusers 0.32.2, with the OSOR 68-channel head and fp32 LoRA (as PEFT). fp8 weights are dequantized in one bit-exact pass (fp8->bf16 copy, then in-place bf16 x fp32 scale) into a reused buffer. |
| `vae_lean.py` | FLUX AutoencoderKL encoder/decoder in plain torch, op for op as diffusers 0.32.2. |
| `pack_format.py` | The `.osorpack` file format: header JSON + execution-ordered units (head, double.0-18, single.0-37), 4096-byte aligned. |
| `build_pack.py` | One-time builder of `pretrained_weights/osor-flux-phase2-fp8.osorpack` (11.9 GiB) from the FLUX base, `weights/fluxfill_phase2.pth` and the fixed prompt embedding. Needs diffusers; the runtime does not. |

## Use

From `osor-fluxfill/`:

```powershell
..\.venv\Scripts\python.exe scripts\cache_prompts_lowvram.py --config configs\phase2.yaml
..\.venv\Scripts\python.exe fast\build_pack.py
..\.venv\Scripts\python.exe fast\osor_fast.py -i ..\assets\example\image-case01.png -m ..\assets\example\image-case01-mask.png -o outputs\example_case01\fast --save_alpha
```

`build_pack.py` reuses `pretrained_weights/flux-fill-dev-fp8-rowwise.safetensors`
(written by `scripts/inference_enhance_lowvram.py`) when present; otherwise it
quantizes the base model itself.

Options: `--io_threads` (default 6), `--buffered_io` (use the OS file cache),
`--host_ring_gb` (host RAM ring, default 3.0), `--no_pin` (pageable copies),
`--slots` (GPU ring slots, default: as many as free VRAM allows after
`--reserve_gb`, default 2.0), `--profile`, `--paste_back`, `--seed`, `-t`, `-g`.

## Measured (image-case01, RTX 4060 Laptop, one run each)

| Version | Launch to exit | Before inference | DiT | Process RAM peak |
|---|---|---|---|---|
| v1 (first fast runtime) | 11.09 s | 2.50 s | 4.78 s | 13.1 GB |
| v3 (this version) | 6.25 s | 1.60 s | 3.43 s | 4.1 GB |

The ~0.3-0.5 s between the end of the VAE encode and the start of the first
DiT block is first-launch cost of a fresh process (CUDA lazy kernel loading,
cuBLAS/cuDNN heuristics for new shapes); forcing eager kernel loading makes
CUDA start-up 1.5 s slower instead.

## Checks

`tests/test_vae_lean.py` (real VAE vs diffusers) and
`tests/test_fast_equivalence.py` (pack -> reader -> GPU ring -> lean FLUX vs the
reference fp8 path, tiny model, 1/2/5 ring slots) both report bit-identical
results.
