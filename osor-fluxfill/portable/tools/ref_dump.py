#!/usr/bin/env python3
"""Run the CUDA torch runtime (fast/osor_fast.py pipeline, same pack, same seed) and save
its noise and intermediate tensors for checking the portable runtime.

Writes to --out:
  noise.bin       fp32: VAE-sample noise [16, H/8, W/8] then DiT noise [L_img, 64]
                  (feed to `osor.exe --noise` so both runtimes start from identical noise)
  moments.bin     VAE encoder output [32, H/8, W/8]
  hidden.bin      transformer input [L_img, 384]
  dit_out.bin     transformer output [L_img, 68]
  composite.bin   latent composite fed to the decoder [16, H/8, W/8]
  decoded.bin     decoder output [3, H, W]
  <stem>.png, alpha/<stem>.png   final outputs (identical to fast/osor_fast.py)
All .bin files are raw little-endian float32 in the same layout osor.exe --dump uses.

Usage (from osor-fluxfill/):
  ../.venv/Scripts/python.exe portable/tools/ref_dump.py -i ../assets/example/image-case01.png
      -m ../assets/example/image-case01-mask.png --out outputs/example_case01/ref_dump
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "fast"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-m", "--mask", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pack", default=os.path.join(ROOT, "pretrained_weights", "osor-flux-phase2-fp8.osorpack"))
    ap.add_argument("-t", type=int, default=400)
    ap.add_argument("-g", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_length", type=int, default=1024)
    a = ap.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from flux_lean import LeanFlux, pack_latents, unpack_latents
    from osor_fast import resize_dims, to_tensor
    from pack_format import read_header, unit_views
    from stream_io import RingReader
    from streamer import BlockStreamer
    from vae_lean import LeanVAE

    os.makedirs(a.out, exist_ok=True)

    def save(name, t):
        t.detach().float().cpu().contiguous().numpy().tofile(os.path.join(a.out, name + ".bin"))

    header, data_start = read_header(a.pack)
    units = header["units"]
    reader = RingReader(a.pack, data_start, units, 3 << 30, threads=6).start()
    image = Image.open(a.input).convert("RGB")
    mask = Image.open(a.mask).convert("L")
    nw, nh = resize_dims(image.width, image.height, a.max_length)
    image_r = image.resize((nw, nh), Image.BICUBIC)
    mask_r = mask.resize((nw, nh), Image.NEAREST)

    bf16 = torch.bfloat16
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    meta = header["meta"]
    head_u, block_u = units[0], units[1:]
    host = torch.frombuffer(reader.buf, dtype=torch.uint8)
    streamer = BlockStreamer(host, reader, block_u, range(1, len(units)), 3)
    o = reader.get(0)
    head = unit_views(host[o:o + head_u["nbytes"]].to(dev), head_u)
    reader.release(0)
    flux = LeanFlux({k[3:]: v for k, v in head.items() if k.startswith("tr.")}, meta, dev, meta["max_linear_numel"])
    vm = meta["vae"]
    vae = LeanVAE({k[4:]: v for k, v in head.items() if k.startswith("vae.")}, len(vm["block_out_channels"]),
                  vm["layers_per_block"], vm["norm_num_groups"])
    sf, shf = vm["scaling_factor"], vm["shift_factor"]
    lq = to_tensor(image_r, np, torch).unsqueeze(0).to(dev)
    mk = to_tensor(mask_r, np, torch).unsqueeze(0).to(dev)

    with torch.no_grad():
        shot = (lq * 2 - 1).float()
        bs = 1
        height, width = shot.shape[-2:]
        H_lat, W_lat = height // 8, width // 8
        ph, pw = H_lat // 2, W_lat // 2
        img_ids = torch.zeros(ph, pw, 3, device=dev, dtype=bf16)
        img_ids[..., 1] = img_ids[..., 1] + torch.arange(ph, device=dev)[:, None]
        img_ids[..., 2] = img_ids[..., 2] + torch.arange(pw, device=dev)[None, :]
        img_ids = img_ids.reshape(-1, 3)

        # vae.encode_sample, split open to keep the moments and the sampling noise
        x = shot.to(dev, dtype=bf16)
        x = vae._conv(x, "encoder.conv_in")
        for i in range(vae.n):
            for j in range(vae.layers):
                x = vae._resnet(x, f"encoder.down_blocks.{i}.resnets.{j}")
            if i < vae.n - 1:
                x = F.pad(x, (0, 1, 0, 1), mode="constant", value=0)
                x = vae._conv(x, f"encoder.down_blocks.{i}.downsamplers.0.conv", stride=2, padding=0)
        x = vae._mid(x, "encoder.mid_block")
        moments = vae._conv(F.silu(vae._gn(x, "encoder.conv_norm_out")), "encoder.conv_out")
        mean, logvar = torch.chunk(moments, 2, dim=1)
        logvar = torch.clamp(logvar, -30.0, 20.0)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn(mean.shape, generator=None, device=x.device, dtype=x.dtype, layout=torch.strided)
        latents_shot = mean + std * eps

        latents_shot = (latents_shot - shf) * sf
        packed_shot = pack_latents(latents_shot, bs, vm["latent_channels"], H_lat, W_lat)
        m = mk.to(dev, dtype=bf16)[:, 0, :, :]
        m = m.view(bs, H_lat, 8, W_lat, 8).permute(0, 2, 4, 1, 3).reshape(bs, 64, H_lat, W_lat)
        packed_mask = pack_latents(m, bs, 64, H_lat, W_lat)
        streamer.start()
        noise = torch.randn_like(packed_shot)
        t_val = a.t / 1000.0
        timestep = torch.full((bs,), t_val, device=dev, dtype=bf16)
        z_t = (1 - t_val) * packed_shot + t_val * noise
        pe = head["prompt.embeds"].repeat(bs, 1, 1)
        ppe = head["prompt.pooled"].repeat(bs, 1)
        txt_ids = torch.zeros(pe.shape[1], 3, device=dev, dtype=bf16)
        hidden = torch.cat([z_t, packed_shot, packed_mask], dim=2)
        guidance = torch.full((bs,), a.g, device=dev, dtype=torch.float32)
        out = flux.forward(hidden, timestep, pe, ppe, txt_ids, img_ids, guidance, streamer)
        v_pred, mask_logits = out[..., :64], out[..., 64:]
        alpha = torch.sigmoid(unpack_latents(mask_logits, H_lat, W_lat))
        pred = unpack_latents(z_t - timestep.view(-1, 1, 1) * v_pred, H_lat, W_lat)
        streamer.close()
        flux.release_scratch()
        pred = (pred / sf) + shf
        latents_shot = (latents_shot / sf) + shf
        composite = pred * alpha + latents_shot * (1 - alpha)
        dec = vae.decode(composite.to(bf16)).float()
        x = torch.clamp((dec + 1) / 2, 0, 1)
        alpha_vis = F.interpolate(alpha.float(), size=(height, width), mode="bilinear")

        with open(os.path.join(a.out, "noise.bin"), "wb") as f:
            f.write(eps.float().cpu().numpy().tobytes())
            f.write(noise.float().cpu().numpy().tobytes())
        save("moments", moments)
        save("hidden", hidden)
        save("dit_out", out)
        save("composite", composite)
        save("decoded", dec)
        res = (x[0].cpu().clamp(0, 1).numpy() * 255).astype(np.uint8).transpose(1, 2, 0)
        a8 = (alpha_vis[0][0].cpu().numpy() * 255).astype(np.uint8)

    stem = os.path.splitext(os.path.basename(a.input))[0]
    res_pil = Image.fromarray(res).resize(image.size, Image.BICUBIC)
    alpha_pil = Image.fromarray(a8).resize(image.size, Image.BILINEAR)
    res_pil.save(os.path.join(a.out, f"{stem}.png"))
    os.makedirs(os.path.join(a.out, "alpha"), exist_ok=True)
    alpha_pil.save(os.path.join(a.out, "alpha", f"{stem}.png"))
    print(f"wrote {a.out} ({nw}x{nh}, {ph * pw} image tokens)")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
