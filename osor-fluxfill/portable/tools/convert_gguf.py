#!/usr/bin/env python3
"""Convert the OSOR weight pack (fast/build_pack.py) into the GGUF file read by the portable runtime.

The values are exactly those of the CUDA runtime (fast/osor_fast.py):
  * DiT block linears stay float8 e4m3 (ggml GGML_TYPE_F8_E4M3) with their fp32
    per-output-row scale ("<linear>.weight_scale", applied by ggml_mul_mat_ext)
  * LoRA A/B stay fp32 (unmerged, as PEFT keeps them)
  * every bf16 tensor (biases, RMSNorm weights, embedders/output head, fixed prompt
    embedding, VAE) is widened to fp32, which is exact
Tensor shapes are written in ggml order (innermost first): a torch [out, in]
weight becomes ggml [in, out]; a conv weight [Cout, Cin, kh, kw] becomes [kw, kh, Cin, Cout].

Layout: tensors in execution order (head, double.0-18, single.0-37) and every tensor
on a 4096-byte boundary (general.alignment = 4096), so each DiT block is one
contiguous, sector-aligned byte range that the runtime reads with unbuffered I/O
and uploads to the GPU in one copy.

Needs only numpy (no torch). Usage, from osor-fluxfill/:
  ../.venv/Scripts/python.exe portable/tools/convert_gguf.py
"""
import argparse
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "fast"))
from pack_format import read_header  # noqa: E402

ALIGN = 4096
GGML_F32, GGML_F8_E4M3 = 0, 43
# gguf metadata value types
U32, I32, F32, STR, ARR = 4, 5, 6, 8, 9


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key, vtype, val):
    out = _s(key) + struct.pack("<I", vtype)
    if vtype == U32:
        return out + struct.pack("<I", val)
    if vtype == I32:
        return out + struct.pack("<i", val)
    if vtype == F32:
        return out + struct.pack("<f", val)
    if vtype == STR:
        return out + _s(val)
    if vtype == ARR:  # (elem_type, list)
        et, items = val
        fmt = {U32: "<I", I32: "<i", F32: "<f"}[et]
        return out + struct.pack("<IQ", et, len(items)) + b"".join(struct.pack(fmt, v) for v in items)
    raise ValueError(vtype)


def _pad(n, a=ALIGN):
    return (n + a - 1) // a * a


def ggml_shape(name, shape):
    """torch shape -> ggml ne (innermost first)."""
    if name.endswith(".weight_scale"):  # [out, 1] -> [out]
        return [shape[0]]
    if name == "prompt.embeds":  # [1, 512, 4096] -> [4096, 512]
        return [shape[2], shape[1]]
    if name == "prompt.pooled":  # [1, 768] -> [768]
        return [shape[1]]
    return list(reversed(shape))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", default=os.path.join(ROOT, "pretrained_weights", "osor-flux-phase2-fp8.osorpack"))
    ap.add_argument("--out", default=os.path.join(ROOT, "pretrained_weights", "osor-flux-phase2-f8.gguf"))
    a = ap.parse_args()

    header, data_start = read_header(a.pack)
    meta = header["meta"]
    src = np.memmap(a.pack, dtype=np.uint8, mode="r")

    # ---- tensor table in execution order ----
    tensors = []  # (gguf name, ggml type, ne, source unit offset, source entry)
    for u in header["units"]:
        prefix = "" if u["name"] == "head" else u["name"] + "."
        for e in u["tensors"]:
            name = prefix + e["name"]
            if len(name) >= 64:
                raise ValueError(f"tensor name too long for ggml: {name}")
            gtype = GGML_F8_E4M3 if e["dtype"] == "F8_E4M3" else GGML_F32
            tensors.append((name, gtype, ggml_shape(e["name"], e["shape"]), data_start + u["offset"], e))

    vm = meta["vae"]
    kvs = [
        _kv("general.architecture", STR, "osor-flux"),
        _kv("general.name", STR, "OSOR-FLUX Phase II, FLUX.1 Fill dev + OSOR LoRA, fp8 e4m3 row-wise block linears"),
        _kv("general.alignment", U32, ALIGN),
        _kv("osor.num_layers", U32, meta["num_layers"]),
        _kv("osor.num_single_layers", U32, meta["num_single_layers"]),
        _kv("osor.num_attention_heads", U32, meta["num_attention_heads"]),
        _kv("osor.attention_head_dim", U32, meta["attention_head_dim"]),
        _kv("osor.axes_dims_rope", ARR, (I32, meta["axes_dims_rope"])),
        _kv("osor.lora_scaling", F32, float(meta["lora_scaling"])),
        _kv("osor.vae.block_out_channels", ARR, (I32, vm["block_out_channels"])),
        _kv("osor.vae.layers_per_block", U32, vm["layers_per_block"]),
        _kv("osor.vae.norm_num_groups", U32, vm["norm_num_groups"]),
        _kv("osor.vae.scaling_factor", F32, float(vm["scaling_factor"])),
        _kv("osor.vae.shift_factor", F32, float(vm["shift_factor"])),
        _kv("osor.vae.latent_channels", U32, vm["latent_channels"]),
        _kv("osor.source.pack", STR, os.path.basename(a.pack)),
        _kv("osor.quantization", STR, meta.get("quantization", "")),
    ]

    infos, off = [], 0
    for name, gtype, ne, _, e in tensors:
        nbytes = int(np.prod(ne)) * (1 if gtype == GGML_F8_E4M3 else 4)
        infos.append(_s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", d) for d in ne)
                     + struct.pack("<IQ", gtype, off))
        off += _pad(nbytes)
    data_size = off

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + b"".join(infos)
    t0 = time.time()
    tmp = a.out + ".tmp"
    with open(tmp, "wb") as f:
        f.write(head)
        f.write(b"\0" * (_pad(len(head)) - len(head)))
        written = 0
        for name, gtype, ne, ubase, e in tensors:
            raw = src[ubase + e["offset"]: ubase + e["offset"] + e["nbytes"]]
            if e["dtype"] == "BF16":
                data = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).tobytes()
            else:
                data = raw.tobytes()
            f.write(data)
            f.write(b"\0" * (_pad(len(data)) - len(data)))
            written += _pad(len(data))
        assert written == data_size, (written, data_size)
    os.replace(tmp, a.out)
    print(f"wrote {a.out}: {len(tensors)} tensors, {os.path.getsize(a.out) / 2**30:.2f} GiB in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
