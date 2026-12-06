"""One-page comparison of the OSOR-FLUX runtimes on one example (English report figure).

Reads the monitor20.py runs (samples.csv, log.txt, resource_usage_phases.csv written by
figure.py) and the result images, and draws: input, mask, each runtime's result, the
difference of the portable result from the baseline, launch-to-exit bars and a table of
peaks and output agreement.

Usage (from osor-fluxfill/):
  ../.venv/Scripts/python.exe tools/perf/compare_runs.py outputs/example_case01
"""
import csv
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CASE = sys.argv[1]
STEM = "image-case01"
INPUT, MASK = "../assets/example/image-case01.png", "../assets/example/image-case01-mask.png"
S = 2
FONT, FONT_SB = r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\seguisb.ttf"
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"

# name, perf dir, output dir, description, inference seconds (None = no result)
RUNS = [
    ("Origin", "perf_origin", "origin", "scripts/inference_enhance.py, unchanged:\nbf16 FLUX .to('cuda') on 8 GB + shared RAM", None),
    ("Baseline", "perf_baseline", "baseline", "scripts/inference_enhance_lowvram.py:\ndiffusers, fp8 blocks streamed from RAM", 5.26),
    ("Fast (CUDA)", "perf_fast_v3", "fast_v3", "fast/osor_fast.py: torch only,\nfp8 pack streamed from disk", 4.34),
    ("Portable (Vulkan)", "perf_portable_vk", "portable_final", "portable/osor.exe: no Python / torch,\nggml Vulkan, fp8 GGUF from disk", 5.61),
    ("Portable (CPU)", "perf_portable_cpu", "portable_cpu", "portable/osor.exe on the CPU only:\nggml CPU backend, 16 threads", 112.41),
]
DEFAULT_NOISE = {"portable_cpu"}  # ran with osor.exe's default seeded noise, not the CUDA runs' noise


def f(size, bold=False):
    return ImageFont.truetype(FONT_SB if bold else FONT, size * S)


def run_stats(perf):
    rows = list(csv.DictReader(open(os.path.join(CASE, perf, "samples.csv"))))
    log = [ln.split(" ", 1) for ln in open(os.path.join(CASE, perf, "log.txt"), encoding="utf-8")]
    t0 = float(log[0][0])
    t_end = next(float(t) for t, s in log if "[monitor] exit code" in s) - t0
    live = [r for r in rows if 0 <= float(r["t"]) - t0 <= t_end]
    pk = lambda k: max(float(r[k]) for r in live)  # noqa: E731
    base = lambda k: float(rows[0][k])  # noqa: E731  (idle value before launch)
    return dict(total=t_end, ws=pk("proc_ws_gb"), priv=pk("proc_private_gb"), vram=pk("proc_vram_gb"),
                shared=pk("shared_gb") - base("shared_gb"), sysram=pk("sys_used_gb"),
                failed=any("OutOfMemoryError" in s for _, s in log))


def agreement(out_dir, kind=""):
    ref = os.path.join(CASE, "baseline", kind, STEM + ".png")
    p = os.path.join(CASE, out_dir, kind, STEM + ".png")
    if not os.path.exists(p):
        return None
    a, b = np.array(Image.open(ref)).astype(np.int64), np.array(Image.open(p)).astype(np.int64)
    mse = float(((a - b) ** 2).mean())
    return "identical" if mse == 0 else f"PSNR {10 * np.log10(255 ** 2 / mse):.1f} dB"


stats = [run_stats(r[1]) for r in RUNS]

# ---------------------------------------------------------------- images
TH = 280 * S
inp = Image.open(INPUT).convert("RGB")
tw = round(TH * inp.width / inp.height)


def thumb(im):
    return im.convert("RGB").resize((tw, TH), Image.LANCZOS)


tiles = [("Input", thumb(inp)), ("Mask", thumb(Image.open(MASK)))]
for name, _, out, _, _ in RUNS:
    p = os.path.join(CASE, out, STEM + ".png")
    tiles.append((name, thumb(Image.open(p)) if os.path.exists(p) else None))
diff = np.abs(np.array(Image.open(os.path.join(CASE, "portable_final", STEM + ".png"))).astype(int)
              - np.array(Image.open(os.path.join(CASE, "baseline", STEM + ".png"))).astype(int)).max(-1)
dimg = Image.fromarray(np.clip(diff * 8, 0, 255).astype(np.uint8)).convert("RGB")
tiles.append(("|Vulkan - Baseline| x8", thumb(dimg)))

W = 1640 * S
L = 40 * S
GAPX = (W - 2 * L - len(tiles) * tw) / (len(tiles) - 1)
TOP = 104 * S
img_bottom = TOP + 26 * S + TH
BAR_TOP = img_bottom + 70 * S
BAR_H, BAR_GAP = 30 * S, 14 * S
TABLE_TOP = BAR_TOP + len(RUNS) * (BAR_H + BAR_GAP) + 60 * S
ROW = 38 * S
H = TABLE_TOP + (len(RUNS) + 2) * ROW + 70 * S

img = Image.new("RGB", (W, H), SURFACE)
d = ImageDraw.Draw(img)
d.text((L, 26 * S), "OSOR-FLUX Phase II on image-case01 (634x959): four runtimes compared (portable on Vulkan and on the CPU)",
       font=f(20, True), fill=INK)
d.text((L, 62 * S), "RTX 4060 Laptop GPU 8 GB, i7-14650HX, 32 GB RAM, NVMe SSD, Windows 11. One monitored run each "
       "(20 Hz sampling, see each run's resource_usage.png).", font=f(12), fill=INK2)

for i, (name, t) in enumerate(tiles):
    x = round(L + i * (tw + GAPX))
    d.text((x, TOP), name, font=f(12, True), fill=INK)
    y = TOP + 26 * S
    if t is None:
        d.rectangle([x, y, x + tw, y + TH], fill="#f4f4f4", outline=AXIS, width=S)
        d.multiline_text((x + tw / 2, y + TH / 2), "no output\n\nCUDA out of memory\nwhile moving the\nbf16 model to GPU",
                         font=f(12), fill=INK2, anchor="mm", align="center", spacing=3 * S)
    else:
        img.paste(t, (x, y))
        d.rectangle([x, y, x + tw, y + TH], outline=AXIS, width=S)

# ---------------------------------------------------------------- bars
d.text((L, BAR_TOP - 34 * S), "Wall time, process launch to exit (s)", font=f(13, True), fill=INK)
LBL = 560 * S
xmax = sorted(s["total"] for s in stats)[-2] * 1.15  # the slowest (CPU) run is drawn as a broken bar
BW = W - L - LBL - 140 * S
for i, ((name, _, _, desc, _), s) in enumerate(zip(RUNS, stats)):
    y = BAR_TOP + i * (BAR_H + BAR_GAP)
    d.text((L, y + BAR_H / 2), name, font=f(12, True), fill=INK, anchor="lm")
    d.multiline_text((L + 150 * S, y + BAR_H / 2), desc, font=f(10), fill=INK2, anchor="lm", spacing=S)
    x0 = L + LBL
    w = BW * s["total"] / xmax
    color = PALETTE[i]
    if s["failed"]:
        for xx in range(int(x0), int(x0 + w), 10 * S):  # hatched: run did not finish
            d.line([(xx, y + BAR_H), (min(xx + BAR_H, x0 + w), y + max(0, BAR_H - (x0 + w - xx)))], fill=color, width=2 * S)
        d.rectangle([x0, y, x0 + w, y + BAR_H], outline=color, width=2 * S)
        lab = f"{s['total']:.1f} s, failed (out of memory)"
    elif s["total"] > xmax:  # broken bar: axis break drawn as two white slashes
        w = BW
        d.rectangle([x0, y, x0 + w, y + BAR_H], fill=color)
        for dx in (0, 9 * S):
            xb = x0 + w * 0.82 + dx
            d.line([(xb - 5 * S, y + BAR_H + 2 * S), (xb + 5 * S, y - 2 * S)], fill=SURFACE, width=4 * S)
        lab = f"{s['total']:.2f} s (axis broken)"
    else:
        d.rectangle([x0, y, x0 + w, y + BAR_H], fill=color)
        lab = f"{s['total']:.2f} s"
    d.text((x0 + w + 8 * S, y + BAR_H / 2), lab, font=f(12, True), fill=INK, anchor="lm")
d.line([(L + LBL, BAR_TOP - 6 * S), (L + LBL, BAR_TOP + len(RUNS) * (BAR_H + BAR_GAP) - BAR_GAP + 6 * S)], fill=AXIS, width=S)

# ---------------------------------------------------------------- table
cols = [("Runtime", 0), ("Launch to exit", 200), ("Inference", 330), ("Process RAM peak\nworking set / private", 450),
        ("System RAM\npeak", 640), ("VRAM peak\n(process)", 760), ("Shared GPU memory\npeak (system RAM)", 880),
        ("Result vs baseline", 1060), ("Alpha vs baseline", 1240), ("Needs", 1400)]
needs = ["Python + torch CUDA,\n24 GB GPU-addressable", "Python + torch CUDA\n+ diffusers", "Python + torch CUDA",
         "osor.exe + DLLs only\n(any Vulkan GPU or CPU)", "osor.exe + DLLs only\n(no GPU needed)"]
d.text((L, TABLE_TOP - 30 * S), "Summary", font=f(13, True), fill=INK)
for name, x in cols:
    d.multiline_text((L + x * S, TABLE_TOP), name, font=f(11, True), fill=INK2, spacing=S)
d.line([(L, TABLE_TOP + 36 * S), (W - L, TABLE_TOP + 36 * S)], fill=AXIS, width=S)
for i, ((name, _, out, _, inf), s) in enumerate(zip(RUNS, stats)):
    y = TABLE_TOP + 44 * S + i * ROW
    ra, aa = agreement(out), agreement(out, "alpha")
    cells = [name, f"{s['total']:.2f} s" + (" (failed)" if s["failed"] else ""), f"{inf:.2f} s" if inf else "-",
             f"{s['ws']:.1f} / {s['priv']:.1f} GB", f"{s['sysram']:.1f} GB", f"{s['vram']:.2f} GB", f"{s['shared']:.2f} GB",
             "reference" if out == "baseline" else (ra or "no output") + ("\n(other noise, see note)" if out in DEFAULT_NOISE else ""),
             "reference" if out == "baseline" else (aa or "no output") + ("\n(other noise, see note)" if out in DEFAULT_NOISE else ""),
             needs[i]]
    for (cn, x), c in zip(cols, cells):
        d.multiline_text((L + x * S, y), c, font=f(11, cn == "Runtime"), fill=INK, spacing=0)
    d.line([(L, y + ROW - 4 * S), (W - L, y + ROW - 4 * S)], fill=GRID, width=S)
yn = TABLE_TOP + 44 * S + len(RUNS) * ROW + 8 * S
d.multiline_text((L, yn), "Inference = model ready to result in memory (baseline: script's own timer; fast / portable: VAE encode + DiT + "
                 "VAE decode phases). Shared GPU memory = system RAM mapped for the GPU (Windows lets the GPU borrow up to "
                 "half of RAM, 15.9 GB here),\nabove the idle level; for Fast (CUDA) it is its page-locked 3 GiB host ring. The portable Vulkan run used the CUDA runs' noise (--noise) so its "
                 "output is directly comparable. The CPU run used osor.exe's default seeded noise, so its removed region differs from the baseline;\n"
                 "against a Vulkan run with the same default noise it agrees at PSNR 50.8 dB (alpha 59.7 dB).",
                 font=f(10), fill=INK2, spacing=2 * S)

out = os.path.join(CASE, "comparison.png")
img.resize((W // S, H // S), Image.LANCZOS).save(out, optimize=True)
with open(os.path.join(CASE, "comparison.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["runtime", "launch_to_exit_s", "failed", "inference_s", "proc_ws_peak_gb", "proc_private_peak_gb",
                "sys_ram_peak_gb", "vram_process_peak_gb", "shared_gpu_mem_peak_gb", "result_vs_baseline", "alpha_vs_baseline"])
    for (name, _, out_dir, _, inf), s in zip(RUNS, stats):
        w.writerow([name, f"{s['total']:.2f}", s["failed"], inf if inf else "", f"{s['ws']:.2f}", f"{s['priv']:.2f}",
                    f"{s['sysram']:.2f}", f"{s['vram']:.2f}", f"{s['shared']:.2f}",
                    "reference" if out_dir == "baseline" else (agreement(out_dir) or "no output"),
                    "reference" if out_dir == "baseline" else (agreement(out_dir, "alpha") or "no output")])
print("wrote", out)
