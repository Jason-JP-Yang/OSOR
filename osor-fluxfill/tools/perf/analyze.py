"""Summarise a monitor_run.py directory per phase; writes summary.json and timeline.json."""
import csv
import json
import os
import re
import sys
from datetime import datetime

out = sys.argv[1]
kind = sys.argv[2]  # "inference" or "prompt"


def read_log():
    rows = []
    with open(os.path.join(out, "log.txt"), encoding="utf-8") as f:
        for line in f:
            ts, _, text = line.rstrip("\n").partition(" ")
            for part in text.split("\r"):
                if part.strip():
                    rows.append((float(ts), part.strip()))
    return rows


log = read_log()
t0 = log[0][0]
t_end = log[-1][0]


def find(pat, last=False):
    hits = [t for t, s in log if re.search(pat, s)]
    if not hits:
        raise KeyError(pat)
    return hits[-1] if last else hits[0]


if kind == "inference":
    m = [(t, s) for t, s in log if re.match(r"\[1/1\]", s)][0]
    dt = float(re.search(r": ([\d.]+)s", m[1]).group(1))
    phases = [
        ("startup", "启动 Python、导入库", t0, find(r"Loading VAE")),
        ("vae", "加载 VAE 和调度器", find(r"Loading VAE"), find(r"\[1/3\]")),
        ("base", "读取 24 GB 底模并量化为 fp8", find(r"\[1/3\]"), find(r"base weights loaded")),
        ("lora", "加载 OSOR LoRA 和输出头，搬上 GPU", find(r"base weights loaded"), find(r"Model ready")),
        ("infer", "推理（VAE 编码 + 一步 DiT + VAE 解码）", m[0] - dt, m[0]),
        ("save", "保存结果并退出", m[0], t_end),
    ]
else:
    phases = [
        ("startup", "启动 Python、导入库", t0, find(r"T5 tokens")),
        ("load", "加载 T5/CLIP/VAE", find(r"T5 tokens"), find(r"Encoding on")),
        ("encode", "文本编码（T5 分层搬上 GPU）", find(r"Encoding on"), find(r"Successfully saved")),
        ("save", "保存并退出", find(r"Successfully saved"), t_end),
    ]

host = []
with open(os.path.join(out, "host.csv")) as f:
    for r in csv.DictReader(f):
        host.append({k: float(v) for k, v in r.items()})

nv = []
with open(os.path.join(out, "nvsmi.csv")) as f:
    for r in csv.reader(f):
        if len(r) < 11:
            continue
        try:
            t = datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
            vals = [float(x) for x in r[1:9]]
        except ValueError:
            continue
        nv.append(dict(t=t, gpu=vals[0], memctl=vals[1], vram=vals[2], vram_total=vals[3], power=vals[4],
                       sm_clk=vals[5], mem_clk=vals[6], temp=vals[7], pcie=f"Gen{r[9].strip()} x{r[10].strip()}"))

ctr = []
with open(os.path.join(out, "gpu_ctr.jsonl")) as f:
    for line in f:
        d = json.loads(line)
        eng = {k.lower(): v for k, v in (d["eng"] or {}).items()}
        peng = {k.lower(): v for k, v in (d["proc_eng"] or {}).items()}
        ctr.append(dict(t=d["t"], e3d=eng.get("3d", 0), copy=eng.get("copy", 0),
                        compute=max([v for k, v in eng.items() if "compute" in k or "cuda" in k] or [0]),
                        p3d=peng.get("3d", 0), pcopy=peng.get("copy", 0),
                        pcompute=max([v for k, v in peng.items() if "compute" in k or "cuda" in k] or [0]),
                        engtypes=sorted(eng), ded=d["ded_mb"], shared=d["shared_mb"],
                        pded=d["proc_ded_mb"], pshared=d["proc_shared_mb"]))


def stats(rows, key, a, b, pad=0.0):
    v = [r[key] for r in rows if a - pad <= r["t"] <= b + pad]
    if not v:
        return None
    return {"avg": round(sum(v) / len(v), 1), "max": round(max(v), 1), "n": len(v)}


summary = {"phases": [], "engtypes_seen": sorted({e for c in ctr for e in c["engtypes"]}),
           "pcie": nv[0]["pcie"] if nv else None, "baseline": {}}
# Baseline = first samples before the child did real work
summary["baseline"] = {
    "sys_used_mb": host[0]["sys_used_mb"], "sys_avail_mb": host[0]["sys_avail_mb"],
    "vram_mb": nv[0]["vram"] if nv else None, "vram_total_mb": nv[0]["vram_total"] if nv else None,
    "ded_mb": ctr[0]["ded"] if ctr else None,
}
for key, name, a, b in phases:
    pad = 0.7 if (b - a) < 3 else 0.0  # coarse counters: widen very short phases
    summary["phases"].append({
        "key": key, "name": name, "start": round(a - t0, 2), "dur": round(b - a, 2),
        "sys_cpu": stats(host, "sys_cpu", a, b), "proc_cpu": stats(host, "proc_cpu", a, b),
        "proc_ws_mb": stats(host, "proc_ws_mb", a, b), "proc_private_mb": stats(host, "proc_private_mb", a, b),
        "sys_used_mb": stats(host, "sys_used_mb", a, b), "disk_read_mbs": stats(host, "disk_read_mbs", a, b),
        "pagefile_mb": stats(host, "pagefile_used_mb", a, b), "threads": stats(host, "proc_threads", a, b),
        "gpu_util": stats(nv, "gpu", a, b), "mem_ctl": stats(nv, "memctl", a, b), "vram_mb": stats(nv, "vram", a, b),
        "power_w": stats(nv, "power", a, b), "sm_clk": stats(nv, "sm_clk", a, b), "temp": stats(nv, "temp", a, b),
        "e3d": stats(ctr, "e3d", a, b, pad), "copy": stats(ctr, "copy", a, b, pad),
        "compute": stats(ctr, "compute", a, b, pad), "p3d": stats(ctr, "p3d", a, b, pad),
        "pcopy": stats(ctr, "pcopy", a, b, pad), "ded_mb": stats(ctr, "ded", a, b, pad),
        "shared_mb": stats(ctr, "shared", a, b, pad), "proc_ded_mb": stats(ctr, "pded", a, b, pad),
        "proc_shared_mb": stats(ctr, "pshared", a, b, pad),
    })
summary["total_wall"] = round(t_end - t0, 2)

timeline = {
    "t0": t0,
    "phases": [{"key": k, "name": n, "a": round(a - t0, 2), "b": round(b - t0, 2)} for k, n, a, b in phases],
    "host": [[round(r["t"] - t0, 2), r["sys_cpu"], r["proc_cpu"], r["proc_private_mb"], r["sys_used_mb"],
              r["disk_read_mbs"]] for r in host],
    "nv": [[round(r["t"] - t0, 2), r["gpu"], r["vram"], r["power"]] for r in nv if r["t"] >= t0 - 1],
    "ctr": [[round(r["t"] - t0, 2), r["e3d"], r["copy"], r["compute"], r["ded"], r["shared"], r["pded"]]
            for r in ctr],
}
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1, ensure_ascii=False)
json.dump(timeline, open(os.path.join(out, "timeline.json"), "w"))

print("engtypes:", summary["engtypes_seen"], "pcie:", summary["pcie"], "baseline:", summary["baseline"])
print(f"{'phase':8} {'start':>6} {'dur':>6} | sysCPU  procCPU | privMB  sysUsedMB diskMB/s | GPU%   VRAM(nvsmi) | 3D    Copy  Comp | dedMB  sharedMB procDed | W")
for p in summary["phases"]:
    g = lambda k, f="max": (p[k] or {}).get(f, "-")  # noqa: E731
    print(f"{p['key']:8} {p['start']:6} {p['dur']:6} | {g('sys_cpu','avg')}/{g('sys_cpu')} {g('proc_cpu','avg')}/{g('proc_cpu')} | "
          f"{g('proc_private_mb')} {g('sys_used_mb')} {g('disk_read_mbs','avg')}/{g('disk_read_mbs')} | "
          f"{g('gpu_util','avg')}/{g('gpu_util')} {g('vram_mb')} | {g('e3d','avg')}/{g('e3d')} {g('copy','avg')}/{g('copy')} "
          f"{g('compute','avg')}/{g('compute')} | {g('ded_mb')} {g('shared_mb')} {g('proc_ded_mb')} | {g('power_w','avg')}/{g('power_w')}")
