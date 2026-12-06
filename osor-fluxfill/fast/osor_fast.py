#!/usr/bin/env python3
"""OSOR-FLUX Phase II fast single-image runtime (no diffusers / transformers / peft).

What it does differently from scripts/inference_enhance_lowvram.py, with the
same numbers (bit-identical output):
  * Imports only torch, numpy and PIL (diffusers + transformers + peft + accelerate
    cost ~5.6 s); FLUX and the VAE are re-implemented op for op in flux_lean.py /
    vae_lean.py. torch is imported in torch::deploy mode, which skips the
    meta/decomposition registrations only torch.compile needs (-0.4 s).
  * Starts reading the weight pack (fast/build_pack.py) at once with 6 parallel
    unbuffered readers into a bounded 3 GiB host ring (fast/stream_io.py), so
    disk I/O overlaps the torch import and host RAM stays ~4 GB, not 12.
  * Pins the host ring and streams DiT blocks into a fixed ring of GPU slots
    sized from free VRAM (fast/streamer.py). During the DiT the GPU never waits
    for weights (checked with --profile: 0 ms idle between blocks).
  * Single-pass bit-exact fp8 dequantization (flux_lean.py).
  * No host synchronisation inside the inference path: phase times come from
    CUDA events, so the CPU keeps queueing work while the GPU runs.
  * Frees GPU memory before exiting and leaves with os._exit (exit ~0.3 s
    instead of 1.9-2.6 s of process teardown).

Usage (from osor-fluxfill/):
  ../.venv/Scripts/python.exe fast/osor_fast.py -i ../assets/example/image-case01.png
      -m ../assets/example/image-case01-mask.png -o outputs/example_case01/fast --save_alpha
"""
import time

_T0 = time.perf_counter()

import argparse  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pack_format import read_header  # noqa: E402  (stdlib only)
from stream_io import RingReader  # noqa: E402  (stdlib only)


def log(msg):
    print(f"[osor-fast {time.perf_counter() - _T0:7.3f}s] {msg}", flush=True)


def resize_dims(width, height, max_length=1024):
    """Same as inference_enhance._calculate_resize_dimensions."""
    if max(width, height) > max_length:
        scale = max_length / float(max(width, height))
        width, height = max(1, int(width * scale)), max(1, int(height * scale))
    return max(16, (width // 16) * 16), max(16, (height // 16) * 16)


def to_tensor(pic, np, torch):
    """torchvision.transforms.functional.to_tensor for 8-bit RGB / L images."""
    img = torch.from_numpy(np.array(pic, np.uint8, copy=True))
    img = img.view(pic.size[1], pic.size[0], len(pic.getbands())).permute((2, 0, 1)).contiguous()
    return img.to(dtype=torch.get_default_dtype()).div(255)


def run(args):
    header, data_start = read_header(args.pack)
    units = header["units"]
    reader = RingReader(args.pack, data_start, units, int(args.host_ring_gb * 2**30), threads=args.io_threads,
                        unbuffered=not args.buffered_io).start()
    log(f"reading weight pack: {header['data_bytes'] / 2**30:.2f} GiB through a {reader.size / 2**30:.2f} GiB host "
        f"ring, {args.io_threads} threads")

    import numpy as np
    from PIL import Image

    image = Image.open(args.input).convert("RGB")
    mask = Image.open(args.mask).convert("L")
    nw, nh = resize_dims(image.width, image.height, args.max_length)
    image_r = image.resize((nw, nh), Image.BICUBIC)
    mask_r = mask.resize((nw, nh), Image.NEAREST)
    log(f"inputs loaded: {image.width}x{image.height} -> {nw}x{nh}")

    # torch::deploy's switch: skip torch._meta_registrations (and with it torch._decomp / _prims / _refs).
    # They only serve torch.compile / fake tensors; eager CUDA kernels are unaffected. Saves ~0.4 s.
    sys.modules.setdefault("torch._meta_registrations", object)
    import torch
    import torch.nn.functional as F

    log("torch imported")
    from flux_lean import LeanFlux, pack_latents, unpack_latents
    from pack_format import unit_views
    from streamer import BlockStreamer
    from vae_lean import LeanVAE

    bf16 = torch.bfloat16
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")

    meta = header["meta"]
    head_u, block_u = units[0], units[1:]
    free, total = torch.cuda.mem_get_info()
    slot = max(u["nbytes"] for u in block_u)
    budget = free - args.reserve_gb * 2**30 - meta["max_linear_numel"] * 2 - head_u["nbytes"]
    K = args.slots or int(min(len(block_u), max(3, budget // slot)))
    host = torch.frombuffer(reader.buf, dtype=torch.uint8)
    streamer = BlockStreamer(host, reader, block_u, range(1, len(units)), K, pin=not args.no_pin,
                             profile=args.profile)
    log(f"CUDA ready: {free / 2**30:.2f} of {total / 2**30:.2f} GiB free; GPU ring {K} slots x {slot / 2**20:.0f} MiB")

    o = reader.get(0)
    head = unit_views(host[o:o + head_u["nbytes"]].to(dev), head_u)
    reader.release(0)
    if args.profile:
        log("head copied")
    flux = LeanFlux({k[3:]: v for k, v in head.items() if k.startswith("tr.")}, meta, dev, meta["max_linear_numel"])
    vm = meta["vae"]
    vae = LeanVAE({k[4:]: v for k, v in head.items() if k.startswith("vae.")}, len(vm["block_out_channels"]),
                  vm["layers_per_block"], vm["norm_num_groups"])
    sf, shf = vm["scaling_factor"], vm["shift_factor"]
    lq = to_tensor(image_r, np, torch).unsqueeze(0).to(dev)
    mk = to_tensor(mask_r, np, torch).unsqueeze(0).to(dev)
    log("head weights on GPU")

    cur = torch.cuda.current_stream()
    marks = {}

    def mark(name):  # GPU-side timestamps: no host sync inside the inference path
        marks[name] = torch.cuda.Event(enable_timing=True)
        marks[name].record(cur)

    with torch.no_grad():
        # ---- same computation as FluxInferenceEnhance.infer ----
        log("inference start")
        mark("start")
        shot = (lq * 2 - 1).float()
        bs = 1
        height, width = shot.shape[-2:]
        H_lat, W_lat = height // 8, width // 8
        ph, pw = H_lat // 2, W_lat // 2
        img_ids = torch.zeros(ph, pw, 3, device=dev, dtype=bf16)
        img_ids[..., 1] = img_ids[..., 1] + torch.arange(ph, device=dev)[:, None]
        img_ids[..., 2] = img_ids[..., 2] + torch.arange(pw, device=dev)[None, :]
        img_ids = img_ids.reshape(-1, 3)

        latents_shot = vae.encode_sample(shot.to(dev, dtype=bf16))
        latents_shot = (latents_shot - shf) * sf
        packed_shot = pack_latents(latents_shot, bs, vm["latent_channels"], H_lat, W_lat)
        m = mk.to(dev, dtype=bf16)[:, 0, :, :]
        m = m.view(bs, H_lat, 8, W_lat, 8).permute(0, 2, 4, 1, 3).reshape(bs, 64, H_lat, W_lat)
        packed_mask = pack_latents(m, bs, 64, H_lat, W_lat)
        # VAE encode is queued on the GPU; set up the block uploader now (host-ring pinning, GPU ring
        # allocation) so it does not compete with the main thread before this point
        streamer.start()
        mark("encode")
        # no sync here: the CPU keeps queueing DiT kernels (and paying CUDA's lazy kernel loading)
        # while the GPU is still busy with the encoder

        noise = torch.randn_like(packed_shot)
        t_val = args.t / 1000.0
        timestep = torch.full((bs,), t_val, device=dev, dtype=bf16)
        z_t = (1 - t_val) * packed_shot + t_val * noise
        pe = head["prompt.embeds"].repeat(bs, 1, 1)
        ppe = head["prompt.pooled"].repeat(bs, 1)
        txt_ids = torch.zeros(pe.shape[1], 3, device=dev, dtype=bf16)
        hidden = torch.cat([z_t, packed_shot, packed_mask], dim=2)
        guidance = torch.full((bs,), args.g, device=dev, dtype=torch.float32)
        out = flux.forward(hidden, timestep, pe, ppe, txt_ids, img_ids, guidance, streamer)
        v_pred, mask_logits = out[..., :64], out[..., 64:]
        alpha = torch.sigmoid(unpack_latents(mask_logits, H_lat, W_lat))
        pred = unpack_latents(z_t - timestep.view(-1, 1, 1) * v_pred, H_lat, W_lat)
        mark("dit")
        streamer.close()          # host-side join only; the uploader finished ahead of compute
        flux.release_scratch()    # freed to the caching allocator (stream-ordered reuse, no sync);
        #                           the decoder reuses the GPU ring's memory without an empty_cache() sync

        pred = (pred / sf) + shf
        latents_shot = (latents_shot / sf) + shf
        composite = pred * alpha + latents_shot * (1 - alpha)
        x = vae.decode(composite.to(bf16)).float()
        x = torch.clamp((x + 1) / 2, 0, 1)
        alpha_vis = F.interpolate(alpha.float(), size=(height, width), mode="bilinear")
        mark("decode")
        res = (x[0].detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8).transpose(1, 2, 0)
        a8 = (alpha_vis[0][0].cpu().numpy() * 255).astype(np.uint8)
        t_end = time.perf_counter() - _T0
        ms = {k: marks[k].elapsed_time(marks["decode"]) / 1e3 for k in marks}  # seconds before decode end
        at = {k: t_end - ms[k] for k in marks}
        log(f"timeline: vae encode done @ {at['encode']:.3f}s; transformer done @ {at['dit']:.3f}s; "
            f"vae decode done @ {at['decode']:.3f}s (GPU: encode {ms['start'] - ms['encode']:.3f}s, "
            f"DiT {ms['encode'] - ms['dit']:.3f}s, decode {ms['dit']:.3f}s)")
        if args.profile:
            busy, gaps = streamer.report()
            st = streamer.stats
            log(f"profile start-up: first upload issued at {st['first_copy_issued_at'] - _T0:.3f}s, first block "
                f"get() returned at {st['first_get_at'] - _T0:.3f}s after waiting {st['first_get_wait_s']:.3f}s; GPU "
                f"started block 0 {marks['encode'].elapsed_time(streamer.start_ev[0]):.0f} ms after the VAE encode")
            log(f"profile: GPU busy {sum(busy) / 1e3:.2f}s (double {sum(busy[:19]) / 1e3:.2f}s, single "
                f"{sum(busy[19:]) / 1e3:.2f}s), GPU idle between blocks {sum(gaps) / 1e3:.3f}s (max {max(gaps):.1f} ms); "
                f"compute waited for uploads {st['compute_wait_s']:.3f}s; uploader waited for disk "
                f"{st['upload_wait_disk_s']:.3f}s, for free slots {st['upload_wait_slot_s']:.3f}s; "
                f"readers waited for host ring {reader.wait_seconds:.3f}s; host register {st['register_s']:.3f}s, "
                f"GPU ring alloc {st['ring_alloc_s']:.3f}s (setup done at {st['setup_done_at'] - _T0:.3f}s)")
        peak_alloc = torch.cuda.max_memory_allocated() / 2**30
        peak_res = torch.cuda.max_memory_reserved() / 2**30

    # free GPU memory now: exiting with live allocations costs ~0.5-1.5 s of teardown
    del head, flux, vae, out, v_pred, mask_logits, alpha, pred, latents_shot, composite, x, alpha_vis, marks
    del shot, lq, mk, hidden, z_t, packed_shot, packed_mask, noise, pe, ppe, m, img_ids, txt_ids
    torch.cuda.empty_cache()

    res_pil = Image.fromarray(res).resize(image.size, Image.BICUBIC)
    alpha_pil = Image.fromarray(a8).resize(image.size, Image.BILINEAR)
    if args.paste_back:
        res_pil = Image.composite(res_pil, image, alpha_pil)
    os.makedirs(args.output, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.input))[0]
    res_pil.save(os.path.join(args.output, f"{stem}.png"))
    if args.save_alpha:
        os.makedirs(os.path.join(args.output, "alpha"), exist_ok=True)
        alpha_pil.save(os.path.join(args.output, "alpha", f"{stem}.png"))
    log(f"saved {os.path.join(args.output, stem + '.png')}; torch peak VRAM allocated {peak_alloc:.2f} GiB, "
        f"reserved {peak_res:.2f} GiB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", required=True, help="input image")
    ap.add_argument("-m", "--mask", required=True, help="binary mask image")
    ap.add_argument("-o", "--output", default="outputs/fast")
    ap.add_argument("--pack", default=os.path.join(os.path.dirname(HERE), "pretrained_weights",
                                                   "osor-flux-phase2-fp8.osorpack"))
    ap.add_argument("-t", "--t", type=int, default=400)
    ap.add_argument("-g", "--g", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_length", type=int, default=1024)
    ap.add_argument("--paste_back", action="store_true")
    ap.add_argument("--save_alpha", action="store_true")
    ap.add_argument("--io_threads", type=int, default=6, help="parallel pack readers")
    ap.add_argument("--buffered_io", action="store_true", help="use the OS file cache instead of unbuffered reads")
    ap.add_argument("--slots", type=int, default=0, help="GPU ring slots (0 = as many as free VRAM allows)")
    ap.add_argument("--reserve_gb", type=float, default=2.0, help="VRAM kept free for activations")
    ap.add_argument("--host_ring_gb", type=float, default=3.0, help="host RAM ring the pack is streamed through")
    ap.add_argument("--no_pin", action="store_true", help="do not page-lock the host ring (pageable copies)")
    ap.add_argument("--profile", action="store_true", help="print per-block GPU busy/idle and wait times")
    args = ap.parse_args()
    try:
        run(args)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)  # skip interpreter + CUDA teardown


if __name__ == "__main__":
    main()
