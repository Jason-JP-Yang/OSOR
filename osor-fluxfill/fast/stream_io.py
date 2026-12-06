"""Bounded, recycled host ring fed by parallel unbuffered reads (standard library only).

RingReader reads the weight pack unit by unit (head, double.0..18, single.0..37)
into a fixed-size host ring allocated with VirtualAlloc. Several threads issue
large sector-aligned unbuffered ReadFile calls (FILE_FLAG_NO_BUFFERING): ~4.5 GiB/s
on the test NVMe with 4+ readers versus ~1 GiB/s with one. Readers wait when the
ring is full; the consumer calls release(i) once unit i has been copied to the
GPU, and the space is reused for later units. Host RAM therefore stays at the
ring size (default 3 GiB) instead of the full 11.9 GiB pack, and the ring is
freed with one VirtualFree call (~0.08 s) instead of being torn down at exit.

The reads release the GIL (ctypes), so they run while the main thread imports
torch. Safe to import before torch.
"""
import ctypes as C
import ctypes.wintypes as W
import threading
import time

SECTOR = 4096

_k32 = C.WinDLL("kernel32", use_last_error=True)
_k32.CreateFileW.restype = W.HANDLE
_k32.CreateFileW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, C.c_void_p, W.DWORD, W.DWORD, W.HANDLE]
_k32.ReadFile.argtypes = [W.HANDLE, C.c_void_p, W.DWORD, C.POINTER(W.DWORD), C.c_void_p]
_k32.SetFilePointerEx.argtypes = [W.HANDLE, C.c_longlong, C.POINTER(C.c_longlong), W.DWORD]
_k32.CloseHandle.argtypes = [W.HANDLE]
_k32.VirtualAlloc.restype = C.c_void_p
_k32.VirtualAlloc.argtypes = [C.c_void_p, C.c_size_t, W.DWORD, W.DWORD]
_k32.VirtualFree.argtypes = [C.c_void_p, C.c_size_t, W.DWORD]
_GENERIC_READ, _SHARE_RW, _OPEN_EXISTING = 0x80000000, 0x3, 3
_NO_BUFFERING, _SEQUENTIAL = 0x20000000, 0x08000000
_INVALID = W.HANDLE(-1).value
_MEM_COMMIT_RESERVE, _MEM_RELEASE, _PAGE_RW = 0x3000, 0x8000, 0x04


class RingReader:
    """Reads `units` (dicts with data-relative "offset"/"nbytes", in order) into a host ring."""

    def __init__(self, path, data_start, units, ring_bytes, threads=6, chunk=16 << 20, unbuffered=True):
        assert data_start % SECTOR == 0 and chunk % SECTOR == 0
        biggest = max(u["nbytes"] for u in units)
        self.size = max(ring_bytes, 2 * biggest) // (64 << 10) * (64 << 10)
        self.addr = _k32.VirtualAlloc(None, self.size, _MEM_COMMIT_RESERVE, _PAGE_RW)
        if not self.addr:
            raise MemoryError(f"VirtualAlloc of {self.size} bytes failed")
        self.buf = (C.c_char * self.size).from_address(self.addr)  # buffer protocol for torch.frombuffer
        self.path, self.data_start, self.units = path, data_start, units
        self.chunk = chunk
        n = len(units)
        self.place = [None] * n            # ring offset of each unit
        self._end = [0] * n                # monotonic end position of each unit
        self._left = [0] * n               # chunks still being read
        self._ready = [False] * n
        self._released = [False] * n
        self._rel = 0
        self._head = self._tail = 0        # monotonic write / free positions
        self._unit, self._off = -1, 0      # chunk dispatch cursor
        self._advancing = False
        self._cv = threading.Condition()
        self._error = None
        self.freed = False
        self.wait_seconds = 0.0            # time readers spent blocked on a full ring
        self._flags = _NO_BUFFERING if unbuffered else _SEQUENTIAL
        self._threads = [threading.Thread(target=self._work, daemon=True) for _ in range(threads)]

    def start(self):
        for t in self._threads:
            t.start()
        return self

    # -- producer side ---------------------------------------------------------------
    def _alloc(self, i):
        """Reserve contiguous ring space for unit i (caller holds the lock)."""
        nbytes = self.units[i]["nbytes"]
        pos = self._head % self.size
        pad = self.size - pos if pos + nbytes > self.size else 0
        t = time.perf_counter()
        while self._head + pad + nbytes - self._tail > self.size:
            if self._error is not None:
                raise self._error
            self._cv.wait()
        self.wait_seconds += time.perf_counter() - t
        self._head += pad
        self.place[i] = self._head % self.size
        self._head += nbytes
        self._end[i] = self._head
        self._left[i] = (nbytes + self.chunk - 1) // self.chunk

    def _next_job(self):
        with self._cv:
            while True:
                if self._error is not None:
                    raise self._error
                if self._unit >= 0 and self._off < self.units[self._unit]["nbytes"]:
                    i, off = self._unit, self._off
                    n = min(self.chunk, self.units[i]["nbytes"] - off)
                    self._off += n
                    return i, off, n
                if self._advancing:  # another reader is reserving space for the next unit
                    self._cv.wait()
                    continue
                nxt = self._unit + 1
                if nxt >= len(self.units):
                    return None
                self._advancing = True
                try:
                    self._alloc(nxt)  # may wait for ring space (releases the lock)
                finally:
                    self._advancing = False
                self._unit, self._off = nxt, 0
                self._cv.notify_all()

    def _work(self):
        h = _k32.CreateFileW(self.path, _GENERIC_READ, _SHARE_RW, None, _OPEN_EXISTING, self._flags, None)
        try:
            if h == _INVALID:
                raise OSError(C.get_last_error(), f"CreateFileW failed for {self.path}")
            got = W.DWORD()
            while True:
                job = self._next_job()
                if job is None:
                    return
                i, off, n = job
                _k32.SetFilePointerEx(h, self.data_start + self.units[i]["offset"] + off, None, 0)
                if not _k32.ReadFile(h, self.addr + self.place[i] + off, n, C.byref(got), None) or got.value != n:
                    raise OSError(C.get_last_error(), f"ReadFile failed ({got.value}/{n} bytes)")
                with self._cv:
                    self._left[i] -= 1
                    if self._left[i] == 0:
                        self._ready[i] = True
                        self._cv.notify_all()
        except BaseException as e:
            with self._cv:
                self._error = e
                self._cv.notify_all()
        finally:
            if h not in (None, _INVALID):
                _k32.CloseHandle(h)

    # -- consumer side ---------------------------------------------------------------
    def get(self, i):
        """Block until unit i is in the ring; return its ring offset."""
        with self._cv:
            while not self._ready[i]:
                if self._error is not None:
                    raise self._error
                self._cv.wait()
        return self.place[i]

    def release(self, i):
        """Unit i has been copied out; its space may be reused (freed in order)."""
        with self._cv:
            self._released[i] = True
            while self._rel < len(self.units) and self._released[self._rel]:
                self._tail = self._end[self._rel]
                self._rel += 1
            self._cv.notify_all()

    def free(self):
        """Release the ring memory. Every view of it must be dead (all units released)."""
        if not self.freed:
            self.freed = True
            _k32.VirtualFree(C.c_void_p(self.addr), 0, _MEM_RELEASE)
