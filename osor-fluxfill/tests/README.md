# OSOR-FLUX low-VRAM / fast-runtime checks (`tests/`)

Plain scripts (no test framework). Run from `osor-fluxfill/` with the repo venv,
for example `..\.venv\Scripts\python.exe tests\test_fast_equivalence.py`.
All use small random FLUX models except `test_vae_lean.py`, which loads the
real FLUX VAE from `pretrained_weights/flux-fill-dev`.

| File | Checks |
|---|---|
| `make_fake_base.py` | Helper: writes a tiny FLUX transformer, VAE, scheduler, prompt embedding and OSOR-style checkpoint to a folder (used by the tests below). |
| `test_streamed.py` | `scripts/inference_enhance_lowvram.py` StreamedGenerator vs the PEFT reference: bf16 mode bit-identical, fp8 mode ~0.7% relative error. |
| `test_opt.py` | Block prefetch and the fp8 weight cache leave fp8 outputs bit-identical. |
| `test_vae_lean.py` | `fast/vae_lean.py` encode+sample and decode vs diffusers `AutoencoderKL`: bit-identical. |
| `test_fast_equivalence.py` | `fast/` pack builder -> unbuffered reader into a small recycled host ring -> GPU ring streamer (pinned and pageable copies, 1/2/5 slots) -> `flux_lean.py` vs the reference fp8 path: bit-identical. |
