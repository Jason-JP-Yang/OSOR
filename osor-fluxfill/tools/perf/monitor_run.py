"""LEGACY (superseded by monitor20.py). Run a command and record system load while it runs.

Used for the first two OSOR-FLUX measurements (perf_inference_before_fix, perf_inference).
Usage: python monitor_run.py <out_dir> -- <command ...>

Writes to <out_dir>:
  log.txt        child stdout/stderr, each line prefixed with a unix timestamp
  host.csv       psutil, every 0.25 s: system/process CPU, RAM, page file, disk read
  nvsmi.csv      nvidia-smi, every 0.25 s: GPU util, VRAM, power, clocks, temp
  gpu_ctr.jsonl  Windows GPU counters via gpu_counters.ps1 (~1.3 s): engine utilisation
                 per type (3D/Copy/...), dedicated/shared VRAM
Summarise with analyze.py.
"""
import csv
import os
import subprocess
import sys
import threading
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
NV_FIELDS = ("timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,"
             "power.draw,clocks.sm,clocks.mem,temperature.gpu,pcie.link.gen.current,pcie.link.width.current")
DGPU_LUID = "luid_0x00000000_0x00f8f6fa"  # RTX 4060 Laptop (from GPU Adapter Memory counters)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # console is GBK
    out = sys.argv[1]
    cmd = sys.argv[sys.argv.index("--") + 1:]
    os.makedirs(out, exist_ok=True)
    stop_file = os.path.join(out, ".stop")
    if os.path.exists(stop_file):
        os.remove(stop_file)

    nv = subprocess.Popen(
        ["nvidia-smi", f"--query-gpu={NV_FIELDS}", "--format=csv,noheader,nounits", "-lms", "250"],
        stdout=open(os.path.join(out, "nvsmi.csv"), "w"), stderr=subprocess.DEVNULL,
    )
    t_start = time.time()
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)

    # venv python.exe on Windows is a launcher: the interpreter is its child process.
    launcher = psutil.Process(child.pid)
    real = launcher
    for _ in range(100):
        kids = launcher.children(recursive=True)
        if kids:
            real = max(kids, key=lambda p: p.memory_info().rss)
            break
        if child.poll() is not None:
            break
        time.sleep(0.05)

    ps = subprocess.Popen(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(HERE, "gpu_counters.ps1"),
         "-TargetPid", str(real.pid), "-Luid", DGPU_LUID, "-OutFile", os.path.join(out, "gpu_ctr.jsonl"),
         "-StopFile", stop_file],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    done = threading.Event()

    def sample_host():
        ncpu = psutil.cpu_count()
        procs = [launcher, real] if real.pid != launcher.pid else [real]
        for p in procs:
            p.cpu_percent(None)
        psutil.cpu_percent(None)
        last_disk = psutil.disk_io_counters()
        last_t = time.time()
        with open(os.path.join(out, "host.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "sys_cpu", "proc_cpu", "proc_threads", "proc_ws_mb", "proc_private_mb",
                        "sys_used_mb", "sys_avail_mb", "pagefile_used_mb", "disk_read_mbs"])
            while not done.is_set():
                time.sleep(0.25)
                now = time.time()
                try:
                    pcpu = sum(p.cpu_percent(None) for p in procs) / ncpu
                    mi = real.memory_info()
                    threads = real.num_threads()
                except psutil.NoSuchProcess:
                    break
                vm = psutil.virtual_memory()
                sw = psutil.swap_memory()
                disk = psutil.disk_io_counters()
                rd = (disk.read_bytes - last_disk.read_bytes) / max(now - last_t, 1e-6) / 2**20
                last_disk, last_t = disk, now
                w.writerow([f"{now:.3f}", psutil.cpu_percent(None), f"{pcpu:.1f}", threads,
                            f"{mi.rss / 2**20:.0f}", f"{getattr(mi, 'private', 0) / 2**20:.0f}",
                            f"{vm.used / 2**20:.0f}", f"{vm.available / 2**20:.0f}",
                            f"{sw.used / 2**20:.0f}", f"{rd:.1f}"])
                f.flush()

    th = threading.Thread(target=sample_host, daemon=True)
    th.start()

    rc = -1
    try:
        with open(os.path.join(out, "log.txt"), "w", encoding="utf-8") as log:
            log.write(f"{t_start:.3f} [monitor] start pid={child.pid} real_pid={real.pid}\n")
            for line in child.stdout:
                line = line.rstrip("\n")
                log.write(f"{time.time():.3f} {line}\n")
                log.flush()
                print(line, flush=True)
            rc = child.wait()
            log.write(f"{time.time():.3f} [monitor] exit code {rc}\n")
        time.sleep(1.5)  # catch the tail
    finally:
        done.set()
        open(stop_file, "w").close()
        th.join(timeout=5)
        nv.terminate()
        try:
            ps.wait(timeout=10)
        except subprocess.TimeoutExpired:
            ps.kill()
        if child.poll() is None:
            child.kill()
        os.remove(stop_file)
    print(f"[monitor] exit code {rc}, wall {time.time() - t_start:.1f}s, data in {out}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
