"""Render a stacked resource-usage figure (English) from a monitor20.py run.

Usage: python figure.py <run_dir> <out_png> <subtitle>
"""
import csv
import math
import re
import sys

from PIL import Image, ImageDraw, ImageFont

RUN, OUT, SUBTITLE = sys.argv[1], sys.argv[2], sys.argv[3]
S = 2  # supersampling factor
FONT = r"C:\Windows\Fonts\segoeui.ttf"
FONT_SB = r"C:\Windows\Fonts\seguisb.ttf"

# Reference categorical palette (validated: CVD adjacent dE >= 11.8, normal-vision >= 20.5), fixed order
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK, INK2 = "#191919", "#666666"
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
DIVIDER = "#7a7a7a"


def f(size, bold=False):
    return ImageFont.truetype(FONT_SB if bold else FONT, size * S)


def hex_rgb(h, a=255):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) + (a,)


# ---------------------------------------------------------------- data
rows = list(csv.DictReader(open(f"{RUN}/samples.csv")))
log = []
for line in open(f"{RUN}/log.txt", encoding="utf-8"):
    ts, _, text = line.rstrip("\n").partition(" ")
    log.append((float(ts), text.strip()))
t0 = log[0][0]


def at(pat):
    return next(t for t, s in log if re.search(pat, s)) - t0


t_end = at(r"\[monitor\] exit code")
if any("[osor-ggml" in s for _, s in log):  # portable/osor.exe run (timeline times = seconds since process creation)
    tl = next(s for _, s in log if "timeline:" in s)
    w, s0 = next((w, s) for w, s in log if s.startswith("[osor-ggml"))
    T0_wall = w - float(re.match(r"\[osor-ggml\s+([\d.]+)s\]", s0).group(1))
    ev = {k: T0_wall + float(v) - t0 for k, v in re.findall(r"(vae encode done|transformer done|vae decode done) @ ([\d.]+)s", tl)}
    enc, dit, dec = ev["vae encode done"], ev["transformer done"], ev["vae decode done"]
    b_inf = at(r"head weights on device")
    bounds = [0.0, at(r"\] device: "), b_inf, enc, dit, dec, t_end]
    if any(re.search(r"\] device: CPU", s) for _, s in log):  # CPU backend
        phases = ["Launch + ggml backends\n(weight reads start)", "Inputs + head\nweights (host)",
                  "VAE encode\n(CPU)", "DiT: 57 blocks on CPU\n(weights from host ring)", "VAE decode\n(CPU)",
                  "Resize, save\n+ exit"]
    else:
        phases = ["Launch + ggml backends\n(weight reads start)", "Inputs + head\nweights to GPU",
                  "VAE encode (DiT set-up,\nblock uploads overlap)", "DiT: 57 blocks\nstreamed from disk",
                  "VAE decode\n+ readback", "Resize, save\n+ exit"]
    INFER_LABEL = f"inference = phases 3-5 = {dec - b_inf:.2f} s"
elif any("[osor-fast" in s for _, s in log):  # fast/osor_fast.py run
    tl = next((s for _, s in log if "timeline:" in s), None)
    if tl:  # v2+: GPU-event timeline "<name> @ <t>s", t = seconds since the runtime's own start
        w, s0 = next((w, s) for w, s in log if s.startswith("[osor-fast"))
        T0_wall = w - float(re.match(r"\[osor-fast\s+([\d.]+)s\]", s0).group(1))
        ev = {k: T0_wall + float(v) - t0 for k, v in re.findall(r"(vae encode done|transformer done|vae decode done) @ ([\d.]+)s", tl)}
        enc, dit, dec = ev["vae encode done"], ev["transformer done"], ev["vae decode done"]
    else:
        enc, dit, dec = at(r"vae encode done"), at(r"transformer done"), at(r"vae decode done")
    b_inf, e_inf = at(r"head weights on GPU"), dec
    bounds = [0.0, at(r"torch imported"), b_inf, enc, dit, e_inf, t_end]
    phases = ["Python start + torch import\n(weight reads start at once)", "CUDA init + head\nweights to GPU",
              "VAE encode\n+ input upload", "DiT: 57 blocks\nstreamed from RAM", "VAE decode\n+ postprocess",
              "Save + exit\n(OS process teardown)"]
    INFER_LABEL = f"inference = phases 3-5 = {e_inf - b_inf:.2f} s"
elif any("Loading Flux Generator Enhance" in s for _, s in log):  # original scripts/inference_enhance.py run
    has = lambda pat: any(re.search(pat, s) for _, s in log)  # noqa: E731
    head = [0.0, at(r"^Loading VAE"), at(r"^Loading Flux Generator Enhance"), at(r"trainable params")]
    names = ["Python start\n+ imports", "Load VAE + scheduler\n(VAE to GPU)", "Build FLUX bf16 + LoRA\n(weights memory-mapped)"]
    if has(r"OutOfMemoryError"):
        bounds = head + [at(r"^Traceback"), t_end]
        phases = names + [".to('cuda'): bf16 weights\ninto VRAM + shared RAM", "CUDA out of\nmemory, exit"]
        oom = next(s for _, s in log if "OutOfMemoryError" in s)
        alloc = re.search(r"([\d.]+ GiB) is allocated by PyTorch", oom)
        INFER_LABEL = f"no result: CUDA out of memory after {alloc.group(1) if alloc else '?'} allocated (VRAM + shared)"
    else:
        img_line = next((t, s) for t, s in log if s.startswith("[1/1]"))
        avg = float(re.search(r"Average Inference Time: ([\d.]+)s", next(s for _, s in log if "Average Inference" in s)).group(1))
        bounds = head + [at(r"^Loading weights from"), img_line[0] - t0, at(r"^All results saved"), t_end]
        phases = names + [".to('cuda') (VRAM +\nshared system RAM)", "Load OSOR weights\n+ prompt embeds",
                          f"Inference ({avg:.2f} s)\n+ image I/O", "Exit\n(CUDA teardown)"]
        INFER_LABEL = f"inference = {avg:.2f} s"
else:  # scripts/inference_enhance_lowvram.py run
    img_line = next((t, s) for t, s in log if s.startswith("[1/1]"))
    infer_s = float(re.search(r": ([\d.]+)s", img_line[1]).group(1))
    bounds = [0.0, at(r"^Loading VAE"), at(r"reading fp8 weight cache"), at(r"base weights loaded from cache"),
              at(r"^Model ready"), img_line[0] - t0, t_end]
    phases = ["Python start\n+ imports", "Load VAE\n+ scheduler", "Read fp8 weight\ncache (11.2 GiB)",
              "Load OSOR LoRA\n+ upload to GPU", f"Inference ({infer_s:.2f} s)\n+ image I/O", "Exit\n(CUDA teardown)"]
    INFER_LABEL = f"inference = {infer_s:.2f} s"

T = [float(r["t"]) - t0 for r in rows]
col = lambda k: [float(r[k]) for r in rows]  # noqa: E731
sys_total = float(rows[0]["sys_total_gb"])

panels = [
    dict(title="CPU utilization, system (% of 24 logical CPUs)", unit="%", pct=True,
         series=[("System total", "sys_cpu", "solid")]),
    dict(title="CPU usage, OSOR process (logical cores busy)", unit=" cores", cap=24,
         series=[("Process tree", "proc_cores", "solid")]),
    dict(title="Memory, OSOR process (GB)", unit=" GB",
         series=[("Working set", "proc_ws_gb", "solid"), ("Private commit", "proc_private_gb", "dash")]),
    dict(title=f"Memory, system in use (GB of {sys_total:.1f} GB)", unit=" GB", cap=sys_total,
         series=[("In use", "sys_used_gb", "solid")]),
    dict(title="Disk active time, PhysicalDisk 0 (C: and D:) (%)", unit="%", pct=True,
         series=[("Active time", "disk_active", "solid")]),
    dict(title="GPU engine utilization, RTX 4060 Laptop (%)", unit="%", pct=True,
         series=[("3D / compute engine (CUDA and Vulkan work)", "gpu_3d", "solid"), ("Copy engine", "gpu_copy", "dash")]),
    dict(title="GPU memory (GB): dedicated 8 GB VRAM, plus shared = system RAM the GPU borrows", unit=" GB",
         cap=8.0 if max(col("shared_gb") + col("vram_gb")) <= 8.0 else None,
         series=[("Dedicated, whole GPU", "vram_gb", "solid"), ("Dedicated, OSOR process", "proc_vram_gb", "dash"),
                 ("Shared, whole GPU", "shared_gb", "dot")]),
]


def time_step(span):
    for s in (1, 2, 5, 10, 20, 30, 60, 120, 300, 600):
        if span / s <= 12:
            return s
    return 1200


def nice_step(span, target=4):
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * mag >= raw:
            return m * mag


def y_range(vals, pct, cap=None):
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 1e-3, abs(hi) * 0.05)
    lo_p, hi_p = lo - 0.06 * span, hi + 0.22 * span  # headroom for the peak label
    if pct or lo >= 0 and lo < 0.25 * span:
        lo_p = 0.0
    step = nice_step(hi_p - lo_p)
    ylo, yhi = math.floor(lo_p / step) * step, math.ceil(hi_p / step) * step
    if pct:
        yhi = min(yhi, 100.0)
    if cap is not None and yhi > cap:
        yhi = cap
    return max(0.0, ylo), yhi, step


# ---------------------------------------------------------------- layout
W = 1600 * S
L, R = 92 * S, 36 * S
TOP = 112 * S
HEAD, PH, GAP = 30 * S, 128 * S, 18 * S
plot_w = W - L - R
xmin, xmax = math.floor(min(T)), math.ceil(max(T))
X = lambda t: L + (t - xmin) / (xmax - xmin) * plot_w  # noqa: E731
TS = time_step(xmax - xmin)
y_after_panels = TOP + len(panels) * (HEAD + PH + GAP)
LABEL_TOP = y_after_panels + 46 * S
ROW_H = 40 * S

# Phase label placement: centred on each phase, pushed to a lower row when it would overlap
lab_font = f(12)
probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
placed, rows_end = [], []
for i, name in enumerate(phases):
    a, b = bounds[i], bounds[i + 1]
    text = f"{i + 1}  {name.splitlines()[0]}\n{name.splitlines()[1]}  ·  {b - a:.2f} s"
    w = probe.multiline_textbbox((0, 0), text, font=lab_font)[2] + 16 * S
    cx = min(max((X(a) + X(b)) / 2, L + w / 2), L + plot_w - w / 2)
    row = 0
    while row < len(rows_end) and rows_end[row] > cx - w / 2:
        row += 1
    if row == len(rows_end):
        rows_end.append(0)
    rows_end[row] = cx + w / 2
    placed.append((i, text, cx, w, row, (X(a) + X(b)) / 2))
n_rows = len(rows_end)
TABLE_TOP = LABEL_TOP + n_rows * ROW_H + 30 * S
TABLE_ROW = 26 * S
H = TABLE_TOP + (len(phases) + 2) * TABLE_ROW + 56 * S

img = Image.new("RGBA", (W, H), SURFACE)
d = ImageDraw.Draw(img)


def dashed(draw, pts, fill, width, on=7 * S, off=5 * S):
    drawn, state = 0.0, True
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        seg = math.hypot(x2 - x1, y2 - y1)
        pos = 0.0
        while pos < seg:
            left = (on if state else off) - drawn
            step = min(left, seg - pos)
            if state:
                ax, ay = x1 + (x2 - x1) * pos / seg, y1 + (y2 - y1) * pos / seg
                bx, by = x1 + (x2 - x1) * (pos + step) / seg, y1 + (y2 - y1) * (pos + step) / seg
                draw.line([(ax, ay), (bx, by)], fill=fill, width=width)
            pos += step
            drawn += step
            if drawn >= (on if state else off) - 1e-9:
                drawn, state = 0.0, not state


# ---------------------------------------------------------------- header
d.text((L, 26 * S), "OSOR-FLUX Phase II: single-image inference, system resource usage", font=f(20, True), fill=INK)
d.text((L, 60 * S), SUBTITLE, font=f(12), fill=INK2)
d.text((L, 80 * S), "Sampled every 50 ms (20 Hz). Dashed vertical lines separate run phases (labelled below). "
       "Time 0 = process launch.", font=f(12), fill=INK2)

# ---------------------------------------------------------------- panels
summary = []
texts = []  # drawn after the phase dividers


def boxed(xy, txt, font, fill, anchor="la", pad=3):
    texts.append((xy, txt, font, fill, anchor, pad))
for pi, p in enumerate(panels):
    color = PALETTE[pi]
    top = TOP + pi * (HEAD + PH + GAP)
    py0, py1 = top + HEAD, top + HEAD + PH
    allv = [v for _, k, _ in p["series"] for v in col(k)]
    ylo, yhi, step = y_range(allv, p.get("pct", False), p.get("cap"))
    Y = lambda v: py1 - (v - ylo) / (yhi - ylo) * PH  # noqa: E731
    boxed((L, top + 4 * S), p["title"], f(13, True), INK)

    # grid + y ticks
    v = ylo
    ticks = []
    while v <= yhi + 1e-9:
        ticks.append(v)
        v += step
    if yhi - ticks[-1] > 1e-6:
        if yhi - ticks[-1] < 0.5 * step:
            ticks.pop()  # keep the capacity label, drop the crowded tick below it
        ticks.append(yhi)  # capacity line (e.g. 8 GB VRAM)
    for v in ticks:
        y = Y(v)
        d.line([(L, y), (L + plot_w, y)], fill=GRID, width=S)
        lab = f"{v:g}" if step >= 1 else f"{v:.{max(0, -math.floor(math.log10(step)) + (1 if step * 10 ** -math.floor(math.log10(step)) == 2.5 else 0))}f}"
        if abs(v - yhi) < 1e-6 and p.get("cap") and abs(yhi - p["cap"]) < 1e-6:
            lab = f"{v:g}"
        d.text((L - 10 * S, y), lab, font=f(11), fill=INK2, anchor="rm")
    for t in range(math.ceil(xmin / TS) * TS, int(xmax) + 1, TS):
        d.line([(X(t), py0), (X(t), py1)], fill=GRID, width=S)
    d.line([(L, py1), (L + plot_w, py1)], fill=AXIS, width=S)

    # series: area wash for the primary series, 2 px lines
    legend = []
    for si, (name, key, style) in enumerate(p["series"]):
        vals = col(key)
        pts = [(X(t), Y(min(max(v, ylo), yhi))) for t, v in zip(T, vals)]
        if style == "solid":
            layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ImageDraw.Draw(layer).polygon([(pts[0][0], py1)] + pts + [(pts[-1][0], py1)], fill=hex_rgb(color, 38))
            img.alpha_composite(layer)
            d = ImageDraw.Draw(img)
            d.line(pts, fill=color, width=2 * S, joint="curve")
        elif style == "dot":
            dashed(d, pts, color, 2 * S, on=2 * S, off=3 * S)
        else:
            dashed(d, pts, color, 2 * S)
        k = max(range(len(vals)), key=lambda i: vals[i])
        pk, pt = vals[k], T[k]
        unit = p["unit"]
        fmt = f"{pk:.1f}{unit}" if unit.strip() != "cores" else f"{pk:.2f}{unit}"
        legend.append((name, style, fmt, pt))
        # peak marker (8 px) with a surface ring
        mx, my = X(pt), Y(pk)
        r = 4 * S
        d.ellipse([mx - r - S, my - r - S, mx + r + S, my + r + S], fill=SURFACE)
        d.ellipse([mx - r, my - r, mx + r, my + r], fill=color)
        if si == 0:
            txt = f"Peak {fmt} at {pt:.1f} s"
            tw = d.textbbox((0, 0), txt, font=f(11))[2]
            tx = mx + 8 * S if mx + 8 * S + tw < L + plot_w else mx - 8 * S - tw
            ty = max(py0 + 2 * S, my - 18 * S)
            boxed((tx, ty), txt, f(11, True), INK)
        summary.append((p["title"], name, key))

    # legend (top right): line key + name + peak, text in ink colours
    x = L + plot_w
    for name, style, fmt, pt in reversed(legend):
        txt = f"{name}   peak {fmt}"
        tw = d.textbbox((0, 0), txt, font=f(11))[2]
        x -= tw
        boxed((x, top + 6 * S), txt, f(11), INK2)
        x -= 30 * S
        ky = top + 6 * S + 8 * S
        if style == "solid":
            d.rectangle([x, ky - 5 * S, x + 22 * S, ky + 5 * S], fill=hex_rgb(color, 38))
            d.line([(x, ky), (x + 22 * S, ky)], fill=color, width=2 * S)
        elif style == "dot":
            dashed(d, [(x, ky), (x + 22 * S, ky)], color, 2 * S, on=2 * S, off=2 * S)
        else:
            dashed(d, [(x, ky), (x + 22 * S, ky)], color, 2 * S, on=5 * S, off=3 * S)
        x -= 20 * S

# x axis labels under the last panel
last_bottom = TOP + (len(panels) - 1) * (HEAD + PH + GAP) + HEAD + PH
for t in range(math.ceil(xmin / TS) * TS, int(xmax) + 1, TS):
    d.text((X(t), last_bottom + 6 * S), f"{t}", font=f(11), fill=INK2, anchor="mt")
d.text((L + plot_w / 2, last_bottom + 24 * S), "Time since process launch (s)", font=f(12), fill=INK2, anchor="mt")

# phase dividers: one dashed line through every panel down to the label area
first_top = TOP + HEAD
for b in bounds:
    dashed(d, [(X(b), first_top - 6 * S), (X(b), LABEL_TOP - 4 * S)], DIVIDER, S, on=6 * S, off=4 * S)

for (xy, txt, font, fill, anchor, pad) in texts:
    bb = d.textbbox(xy, txt, font=font, anchor=anchor)
    d.rectangle([bb[0] - pad * S, bb[1] - pad * S, bb[2] + pad * S, bb[3] + pad * S], fill=SURFACE)
    d.text(xy, txt, font=font, fill=fill, anchor=anchor)

# phase labels with leader lines
for i, text, cx, w, row, mid in placed:
    ly = LABEL_TOP + row * ROW_H
    d.line([(mid, LABEL_TOP - 4 * S), (mid, ly + 2 * S)], fill=AXIS, width=S)
    d.line([(mid, ly + 2 * S), (cx, ly + 2 * S)], fill=AXIS, width=S)
    d.multiline_text((cx, ly + 6 * S), text, font=lab_font, fill=INK, anchor="ma", align="center", spacing=2 * S)

# ---------------------------------------------------------------- phase summary table
cols = [("Phase", 0), ("Duration", 270), ("CPU system\navg / peak %", 380), ("Process CPU\navg / peak cores", 530),
        ("Process RAM peak\nWS / private GB", 690), ("System RAM\npeak GB", 860), ("Disk active\navg / peak %", 980),
        ("GPU 3D\navg / peak %", 1110), ("GPU memory peak GB\nGPU / process / shared", 1240)]
d.text((L, TABLE_TOP - 6 * S), "Per-phase summary", font=f(13, True), fill=INK)
hy = TABLE_TOP + 16 * S
for name, x in cols:
    d.multiline_text((L + x * S, hy), name, font=f(11, True), fill=INK2, spacing=S)
d.line([(L, hy + 34 * S), (L + plot_w, hy + 34 * S)], fill=AXIS, width=S)


def seg(key, a, b):
    v = [float(r[key]) for r in rows if a <= float(r["t"]) - t0 <= b]
    return (sum(v) / len(v), max(v)) if v else (float("nan"), float("nan"))


table = []
for i, name in enumerate(phases):
    a, b = bounds[i], bounds[i + 1]
    cs, pc, ws, pv = seg("sys_cpu", a, b), seg("proc_cores", a, b), seg("proc_ws_gb", a, b), seg("proc_private_gb", a, b)
    su, da, g3 = seg("sys_used_gb", a, b), seg("disk_active", a, b), seg("gpu_3d", a, b)
    vr, pvr, sh = seg("vram_gb", a, b), seg("proc_vram_gb", a, b), seg("shared_gb", a, b)
    cells = [f"{i + 1}  {name.replace(chr(10), ' ')}", f"{b - a:.2f} s", f"{cs[0]:.0f} / {cs[1]:.0f}",
             f"{pc[0]:.2f} / {pc[1]:.2f}", f"{ws[1]:.2f} / {pv[1]:.2f}", f"{su[1]:.2f}", f"{da[0]:.0f} / {da[1]:.0f}",
             f"{g3[0]:.0f} / {g3[1]:.0f}", f"{vr[1]:.2f} / {pvr[1]:.2f} / {sh[1]:.2f}"]
    table.append([name.replace("\n", " "), f"{b - a:.3f}"] + cells[2:])
    y = hy + 40 * S + i * TABLE_ROW
    for (cname, x), c in zip(cols, cells):
        d.text((L + x * S, y), c, font=f(11), fill=INK)
    d.line([(L, y + TABLE_ROW - 6 * S), (L + plot_w, y + TABLE_ROW - 6 * S)], fill=GRID, width=S)
y = hy + 40 * S + len(phases) * TABLE_ROW
d.text((L, y), f"Total wall time (launch to exit): {t_end:.2f} s   ·   {INFER_LABEL}", font=f(11, True), fill=INK)

img.convert("RGB").resize((W // S, H // S), Image.LANCZOS).save(OUT, optimize=True)
with open(OUT.rsplit(".", 1)[0] + "_phases.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["phase", "duration_s", "cpu_sys_avg_peak_pct", "proc_cores_avg_peak", "proc_ram_peak_ws_private_gb",
                "sys_ram_peak_gb", "disk_active_avg_peak_pct", "gpu_3d_avg_peak_pct", "vram_peak_gpu_process_gb"])
    w.writerows(table)
print("bounds", [round(b, 3) for b in bounds], "rows", n_rows, "size", (W // S, H // S))
for r in table:
    print(" | ".join(r))
