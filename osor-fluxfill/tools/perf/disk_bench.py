"""Read throughput of a big file: unbuffered (device speed) vs buffered, 1 vs N threads."""
import ctypes as C
import ctypes.wintypes as W
import mmap
import os
import sys
import threading
import time

PATH = sys.argv[1]
SPAN = int(float(sys.argv[2]) * 2**30)  # bytes to read
k32 = C.WinDLL("kernel32", use_last_error=True)
k32.CreateFileW.restype = W.HANDLE
k32.CreateFileW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, C.c_void_p, W.DWORD, W.DWORD, W.HANDLE]
k32.ReadFile.argtypes = [W.HANDLE, C.c_void_p, W.DWORD, C.POINTER(W.DWORD), C.c_void_p]
k32.SetFilePointerEx.argtypes = [W.HANDLE, C.c_longlong, C.POINTER(C.c_longlong), W.DWORD]
GENERIC_READ, SHARE_RW, OPEN_EXISTING = 0x80000000, 0x3, 3
NO_BUFFERING, SEQUENTIAL = 0x20000000, 0x08000000


def run(nthreads, chunk, unbuffered, offset):
    buf = mmap.mmap(-1, SPAN)  # page-aligned destination, like the runtime
    base = C.addressof(C.c_char.from_buffer(buf))
    nchunks = SPAN // chunk
    nxt = [0]
    lock = threading.Lock()

    def worker():
        h = k32.CreateFileW(PATH, GENERIC_READ, SHARE_RW, None, OPEN_EXISTING,
                            (NO_BUFFERING if unbuffered else SEQUENTIAL), None)
        got = W.DWORD()
        while True:
            with lock:
                i = nxt[0]
                nxt[0] += 1
            if i >= nchunks:
                break
            k32.SetFilePointerEx(h, offset + i * chunk, None, 0)
            if not k32.ReadFile(h, base + i * chunk, chunk, C.byref(got), None):
                raise OSError(C.get_last_error())
        k32.CloseHandle(h)

    t = time.perf_counter()
    ths = [threading.Thread(target=worker) for _ in range(nthreads)]
    [x.start() for x in ths]
    [x.join() for x in ths]
    dt = time.perf_counter() - t
    del base
    buf.close()
    return SPAN / dt / 2**30


size = os.path.getsize(PATH)
# Use different file regions per test so the OS cache does not help unbuffered runs
for i, (n, ch, unb) in enumerate([(1, 64 << 20, True), (4, 16 << 20, True), (8, 8 << 20, True), (4, 16 << 20, False)]):
    off = (i * SPAN) % (size - SPAN) // 4096 * 4096
    print(f"{'unbuffered' if unb else 'buffered  '} threads={n} chunk={ch >> 20}MB: {run(n, ch, unb, off):.2f} GiB/s")
