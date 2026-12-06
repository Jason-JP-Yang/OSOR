"""OSOR weight pack: one file, tensors grouped in execution order.

Layout
    b"OSORPACK" | u64 little-endian header length | header JSON | zero padding
    data region, starting at a 4096-byte boundary

The header lists *units* in the order the runtime needs them:
    unit 0 "head"      prompt embedding, transformer embedders/output head, VAE
    units "double.i"   FLUX double-stream blocks 0..18
    units "single.i"   FLUX single-stream blocks 0..37
Each unit starts on a 4096-byte boundary (unbuffered I/O needs sector-aligned
offsets) and each tensor inside a unit on a 256-byte boundary, so a unit can be
copied to the GPU in one transfer and its tensors used as zero-copy views.

Header parsing needs only the standard library; writing and tensor views need torch.
"""
import json
import struct

MAGIC = b"OSORPACK"
VERSION = 1
UNIT_ALIGN = 4096
TENSOR_ALIGN = 256
ITEMSIZE = {"F8_E4M3": 1, "BF16": 2, "F32": 4}


def _align(n, a):
    return (n + a - 1) // a * a


def read_header(path):
    """Return (header, data_start). Standard library only."""
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError(f"{path} is not an OSOR pack")
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    if header.get("version") != VERSION:
        raise ValueError(f"Unsupported pack version {header.get('version')}")
    return header, _align(16 + n, UNIT_ALIGN)


def _dtype_name(t):
    import torch

    return {torch.float8_e4m3fn: "F8_E4M3", torch.bfloat16: "BF16", torch.float32: "F32"}[t.dtype]


def write_pack(path, meta, units):
    """units: list of (unit_name, [(tensor_name, cpu_tensor), ...])."""
    layout, pos = [], 0
    for uname, tensors in units:
        # widest dtypes first keeps every view naturally aligned; stable order otherwise
        tensors = sorted(tensors, key=lambda kv: -ITEMSIZE[_dtype_name(kv[1])])
        entries, off = [], 0
        for tname, t in tensors:
            off = _align(off, TENSOR_ALIGN)
            nbytes = t.numel() * t.element_size()
            entries.append({"name": tname, "dtype": _dtype_name(t), "shape": list(t.shape), "offset": off,
                            "nbytes": nbytes})
            off += nbytes
        size = _align(off, UNIT_ALIGN)
        layout.append(({"name": uname, "offset": pos, "nbytes": size, "tensors": entries}, tensors))
        pos += size
    header = {"format": "osor-flux-pack", "version": VERSION, "meta": meta, "data_bytes": pos,
              "units": [u for u, _ in layout]}
    hbytes = json.dumps(header).encode()
    data_start = _align(16 + len(hbytes), UNIT_ALIGN)
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<Q", len(hbytes)) + hbytes)
        f.write(b"\0" * (data_start - 16 - len(hbytes)))
        for u, tensors in layout:
            written = 0
            for e, (_, t) in zip(u["tensors"], tensors):
                f.write(b"\0" * (e["offset"] - written))
                f.write(t.detach().contiguous().cpu().reshape(-1).view(__import__("torch").uint8).numpy())
                written = e["offset"] + e["nbytes"]
            f.write(b"\0" * (u["nbytes"] - written))
    return header, data_start


def unit_views(buf_u8, unit, base=0):
    """Tensor views for one unit inside a uint8 tensor (CPU or GPU) holding that unit at `base`."""
    import torch

    dt = {"F8_E4M3": torch.float8_e4m3fn, "BF16": torch.bfloat16, "F32": torch.float32}
    out = {}
    for e in unit["tensors"]:
        a = base + e["offset"]
        out[e["name"]] = buf_u8[a:a + e["nbytes"]].view(dt[e["dtype"]]).view(e["shape"])
    return out
