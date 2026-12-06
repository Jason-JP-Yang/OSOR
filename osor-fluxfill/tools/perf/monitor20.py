"""Run a command and sample system load at 20 Hz while it runs.

Usage: python monitor20.py <out_dir> -- <command ...>

<out_dir>/samples.csv  one row every 50 ms:
  sys_cpu        % Processor Time, all logical CPUs (Windows PDH)
  proc_cores     CPU time of the command's process tree per wall second (1.0 = one core)
  proc_ws_gb     process working set;  proc_private_gb: process private commit
  sys_used_gb    system physical memory in use (total - available)
  disk_active    PhysicalDisk "0 C: D:" active time % (100 - % Idle Time, as Task Manager)
  disk_read_mbs  same disk, read MB/s
  gpu_3d/copy    RTX 4060 engine utilisation %, busiest engine of the type, all processes (Task Manager)
  proc_3d        3D/compute engine utilisation of the command's process only
  vram_gb        dedicated GPU memory in use on the RTX 4060, all processes
  proc_vram_gb   dedicated GPU memory of the command's process; shared_gb: shared GPU memory
<out_dir>/nvsmi.csv    nvidia-smi every 100 ms (GPU util, VRAM, power, clocks)
<out_dir>/log.txt      command output, each line prefixed with its unix timestamp
"""
import csv
import ctypes as C
import ctypes.wintypes as W
import os
import subprocess
import sys
import threading
import time

import psutil

PERIOD = 0.05
DGPU = "0x00f8f6fa"  # RTX 4060 Laptop adapter LUID (low part)
DISK = "0 C: D:"
PDH_MORE_DATA = 0x800007D2
FMT = 0x200 | 0x8000  # PDH_FMT_DOUBLE | PDH_FMT_NOCAP100


class _Val(C.Structure):
    _fields_ = [("CStatus", W.DWORD), ("d", C.c_double)]


class _Item(C.Structure):
    _fields_ = [("name", W.LPWSTR), ("v", _Val)]


class Pdh:
    def __init__(self, paths):
        self.dll = C.WinDLL("pdh")
        self.dll.PdhGetFormattedCounterArrayW.restype = C.c_uint32
        self.q = C.c_void_p()
        self.dll.PdhOpenQueryW(None, 0, C.byref(self.q))
        self.h = {}
        for key, path in paths.items():
            h = C.c_void_p()
            st = self.dll.PdhAddEnglishCounterW(self.q, path, 0, C.byref(h))
            if st != 0:
                raise OSError(f"PdhAddEnglishCounter {path}: {st & 0xffffffff:#x}")
            self.h[key] = h
        self.dll.PdhCollectQueryData(self.q)

    def collect(self):
        self.dll.PdhCollectQueryData(self.q)
        return {k: self._read(h) for k, h in self.h.items()}

    def _read(self, h):
        size, n = W.DWORD(0), W.DWORD(0)
        if self.dll.PdhGetFormattedCounterArrayW(h, FMT, C.byref(size), C.byref(n), None) != PDH_MORE_DATA:
            return {}
        buf = (C.c_byte * size.value)()
        self.dll.PdhGetFormattedCounterArrayW(h, FMT, C.byref(size), C.byref(n), buf)
        it = C.cast(buf, C.POINTER(_Item))
        return {it[i].name: it[i].v.d for i in range(n.value) if it[i].v.CStatus in (0, 1)}


def engine_util(rows, engtype, pids=None):
    """Busiest engine of `engtype` on the dGPU, summed over processes (or only `pids`)."""
    per_engine = {}
    for name, v in rows.items():
        low = name.lower()
        if DGPU not in low or "_engtype_" not in low or not low.split("_engtype_")[1].startswith(engtype):
            continue
        if pids is not None and not any(low.startswith(f"pid_{p}_") for p in pids):
            continue
        eng = low.split("_eng_")[1]
        per_engine[eng] = per_engine.get(eng, 0.0) + v
    return min(100.0, max(per_engine.values(), default=0.0))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = sys.argv[1]
    cmd = sys.argv[sys.argv.index("--") + 1:]
    if os.path.exists(cmd[0]):
        cmd[0] = os.path.abspath(cmd[0])  # CreateProcess does not search "./x/y.exe" style paths reliably
    os.makedirs(out, exist_ok=True)

    pdh = Pdh({
        "cpu": r"\Processor(_Total)\% Processor Time",
        "idle": r"\PhysicalDisk(*)\% Idle Time",
        "rd": r"\PhysicalDisk(*)\Disk Read Bytes/sec",
        "eng": r"\GPU Engine(*)\Utilization Percentage",
        "ded": r"\GPU Adapter Memory(*)\Dedicated Usage",
        "shared": r"\GPU Adapter Memory(*)\Shared Usage",
        "pded": r"\GPU Process Memory(*)\Dedicated Usage",
    })
    nv = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu",
         "--format=csv,noheader,nounits", "-lms", "100"],
        stdout=open(os.path.join(out, "nvsmi.csv"), "w"), stderr=subprocess.DEVNULL)

    done = threading.Event()
    state = {"procs": []}

    def sampler():
        nxt = time.perf_counter()
        last_cpu, last_t = None, None
        with open(os.path.join(out, "samples.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "sys_cpu", "proc_cores", "proc_ws_gb", "proc_private_gb", "sys_used_gb", "sys_total_gb",
                        "disk_active", "disk_read_mbs", "gpu_3d", "gpu_copy", "proc_3d", "vram_gb", "proc_vram_gb",
                        "shared_gb"])
            while not done.is_set():
                nxt += PERIOD
                time.sleep(max(0.0, nxt - time.perf_counter()))
                now = time.time()
                r = pdh.collect()
                procs = state["procs"]
                pids = [p.pid for p in procs]
                cpu_s, ws, priv = 0.0, 0, 0
                for p in procs:
                    try:
                        ct = p.cpu_times()
                        cpu_s += ct.user + ct.system
                        mi = p.memory_info()
                        ws += mi.rss
                        priv += getattr(mi, "private", 0)
                    except psutil.Error:
                        pass
                cores = 0.0 if last_cpu is None else max(0.0, (cpu_s - last_cpu) / (now - last_t))
                last_cpu, last_t = cpu_s, now
                vm = psutil.virtual_memory()
                ded = sum(v for k, v in r["ded"].items() if DGPU in k.lower())
                sh = sum(v for k, v in r["shared"].items() if DGPU in k.lower())
                pded = sum(v for k, v in r["pded"].items()
                           if DGPU in k.lower() and any(k.lower().startswith(f"pid_{p}_") for p in pids))
                g = 2**30
                w.writerow([f"{now:.3f}", f"{r['cpu'].get('_Total', 0):.1f}", f"{cores:.2f}", f"{ws / g:.3f}",
                            f"{priv / g:.3f}", f"{(vm.total - vm.available) / g:.3f}", f"{vm.total / g:.2f}",
                            f"{max(0.0, 100 - r['idle'].get(DISK, 100)):.1f}",
                            f"{r['rd'].get(DISK, 0) / 2**20:.1f}",
                            # 3D engine (CUDA work) or compute engines (Vulkan compute queues), whichever is busier
                            f"{max(engine_util(r['eng'], '3d'), engine_util(r['eng'], 'compute')):.1f}",
                            f"{engine_util(r['eng'], 'copy'):.1f}",
                            f"{max(engine_util(r['eng'], '3d', pids), engine_util(r['eng'], 'compute', pids)):.1f}",
                            f"{ded / g:.3f}", f"{pded / g:.3f}", f"{sh / g:.3f}"])

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    time.sleep(1.0)  # one second of idle baseline before the command starts

    t_start = time.time()
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    try:
        child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                 text=True, encoding="utf-8", errors="replace", bufsize=1)
    except BaseException:
        done.set()
        nv.terminate()
        raise
    launcher = psutil.Process(child.pid)
    state["procs"] = [launcher]

    def track_children():  # the venv python.exe launcher starts the real interpreter as a child
        while child.poll() is None:
            try:
                state["procs"] = [launcher] + launcher.children(recursive=True)
            except psutil.Error:
                pass
            time.sleep(0.2)

    threading.Thread(target=track_children, daemon=True).start()

    rc = -1
    try:
        with open(os.path.join(out, "log.txt"), "w", encoding="utf-8") as log:
            log.write(f"{t_start:.3f} [monitor] start\n")
            for line in child.stdout:
                for part in line.rstrip("\n").split("\r"):
                    if part.strip():
                        log.write(f"{time.time():.3f} {part}\n")
                        log.flush()
                        print(part, flush=True)
            rc = child.wait()
            log.write(f"{time.time():.3f} [monitor] exit code {rc}\n")
        time.sleep(1.0)  # idle tail
    finally:
        done.set()
        th.join(timeout=5)
        nv.terminate()
        if child.poll() is None:
            child.kill()
    print(f"[monitor] exit code {rc}, wall {time.time() - t_start:.1f}s, data in {out}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
