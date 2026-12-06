"""How long does a CUDA process with big host + GPU allocations take to disappear after it is told to exit?

Spawns itself as a child that allocates host memory (anonymous mapping) and VRAM, then exits
with one of several methods; the parent measures from the child's "exiting" line to process end.
Usage: python tools/perf/exit_bench.py
"""
import mmap
import os
import subprocess
import sys
import time


def child(method, host_gb, vram_gb):
    import ctypes

    import torch

    buf = mmap.mmap(-1, int(host_gb * 2**30))
    mv = memoryview(buf)
    for off in range(0, len(buf), 4096):  # touch every page, like the weight reader does
        mv[off] = 1
    x = torch.empty(int(vram_gb * 2**30), dtype=torch.uint8, device="cuda")
    x.fill_(1)
    torch.cuda.synchronize()
    if method == "free_first":
        del x
        torch.cuda.empty_cache()
        mv.release()
        buf.close()
    print("exiting", flush=True)
    if method in ("os_exit", "free_first"):
        os._exit(0)
    elif method == "terminate":
        k32 = ctypes.WinDLL("kernel32")
        k32.TerminateProcess(ctypes.c_void_p(-1), 0)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        child(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))
    else:
        for method in ("os_exit", "terminate", "free_first"):
            for host_gb, vram_gb in ((12, 6), (3, 6)):
                p = subprocess.Popen([sys.executable, __file__, method, str(host_gb), str(vram_gb)],
                                     stdout=subprocess.PIPE, text=True)
                for line in p.stdout:
                    if line.startswith("exiting"):
                        t = time.perf_counter()
                        break
                p.wait()
                print(f"{method:10s} host {host_gb:>2} GB, VRAM {vram_gb} GB: exit took {time.perf_counter() - t:.2f} s")
