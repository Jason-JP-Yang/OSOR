#!/usr/bin/env python3
"""Compare a portable-runtime run (osor.exe --dump) with the torch reference (ref_dump.py).

Prints, per intermediate tensor, the relative L2 error and max abs error, and for the
final images PSNR / max pixel difference (result and alpha).

Usage (from osor-fluxfill/):
  ../.venv/Scripts/python.exe portable/tools/compare.py outputs/example_case01/ref_dump
      outputs/example_case01/portable_vk [--stem image-case01]
"""
import argparse
import os

import numpy as np
from PIL import Image


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("run")
    ap.add_argument("--stem", default="image-case01")
    ap.add_argument("--dump", default=None, help="dump dir of the run (default: <run>/dump)")
    a = ap.parse_args()
    dump = a.dump or os.path.join(a.run, "dump")
    rows = []
    for name in ("moments", "hidden", "dit_out", "composite", "decoded"):
        rp, dp = os.path.join(a.ref, name + ".bin"), os.path.join(dump, name + ".bin")
        if not (os.path.exists(rp) and os.path.exists(dp)):
            continue
        r, d = np.fromfile(rp, np.float32).astype(np.float64), np.fromfile(dp, np.float32).astype(np.float64)
        if r.shape != d.shape:
            rows.append(f"{name:10s} shape mismatch {r.shape} vs {d.shape}")
            continue
        rel = np.linalg.norm(d - r) / max(np.linalg.norm(r), 1e-30)
        rows.append(f"{name:10s} rel L2 {rel:.3e}  max abs {np.abs(d - r).max():.3e}  (ref rms {np.sqrt(np.mean(r * r)):.3e})")
    print("\n".join(rows))
    for kind, sub in (("result", ""), ("alpha", "alpha")):
        rp = os.path.join(a.ref, sub, a.stem + ".png")
        dp = os.path.join(a.run, sub, a.stem + ".png")
        if os.path.exists(rp) and os.path.exists(dp):
            r, d = np.array(Image.open(rp)), np.array(Image.open(dp))
            diff = np.abs(r.astype(int) - d.astype(int))
            print(f"{kind:7s} PSNR {psnr(r, d):6.2f} dB  max |diff| {diff.max():3d}  mean |diff| {diff.mean():.3f}  "
                  f"pixels differing {np.mean(diff.reshape(diff.shape[0], diff.shape[1], -1).max(-1) > 0) * 100:.1f}%")


if __name__ == "__main__":
    main()
