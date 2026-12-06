"""Streams FLUX block weights from the host ring into a fixed ring of GPU slots.

A background thread:
  1. page-locks the host ring once (cudaHostRegister, ~0.01 s for 3 GiB) so copies
     are true asynchronous DMA (~11.8 GiB/s on PCIe 4.0 x8) instead of
     host-blocking pageable copies,
  2. allocates the GPU ring (K slots of the largest unit) once,
  3. for each block i: waits for the RingReader to have unit i, waits (GPU side)
     until block i-K has finished with slot i % K, copies the unit on a side
     stream, waits for that DMA and hands the host space back to the reader,
  4. after the last block, unregisters and frees the host ring (off the critical path).
The compute stream waits on unit i's copy event before running block i. GPU
memory use is fixed and known up front; nothing grows through the allocator.
"""
import threading
import time

import torch

from pack_format import unit_views


class BlockStreamer:
    def __init__(self, host_u8, reader, units, unit_ids, slots, device="cuda", pin=True, profile=False):
        self.host, self.reader, self.units, self.unit_ids = host_u8, reader, units, list(unit_ids)
        self.slot_bytes = max(u["nbytes"] for u in units)
        self.K = max(1, min(slots, len(units)))
        self.device, self.pin, self.profile = device, pin, profile
        self.ring = None
        self.copy_stream = torch.cuda.Stream(device=device)
        n = len(units)
        self.up_ev, self.done_ev, self.views = [None] * n, [None] * n, [None] * n
        self.start_ev = [None] * n
        self.cv = threading.Condition()
        self.error = None
        self.stats = {"compute_wait_s": 0.0, "upload_wait_disk_s": 0.0, "upload_wait_slot_s": 0.0}
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        registered = False
        try:
            t0 = time.perf_counter()
            if self.pin:
                registered = torch.cuda.cudart().cudaHostRegister(self.reader.addr, self.reader.size, 0) \
                    == torch.cuda.cudart().cudaError.success
            t1 = time.perf_counter()
            self.ring = torch.empty(self.K * self.slot_bytes, dtype=torch.uint8, device=self.device)
            self.stats["register_s"], self.stats["ring_alloc_s"] = t1 - t0, time.perf_counter() - t1
            self.stats["setup_done_at"] = time.perf_counter()
            for i, u in enumerate(self.units):
                t = time.perf_counter()
                ro = self.reader.get(self.unit_ids[i])
                t2 = time.perf_counter()
                j = i - self.K
                if j >= 0:
                    with self.cv:
                        while self.done_ev[j] is None:
                            self.cv.wait()
                self.stats["upload_wait_disk_s"] += t2 - t
                self.stats["upload_wait_slot_s"] += time.perf_counter() - t2
                base = (i % self.K) * self.slot_bytes
                with torch.cuda.stream(self.copy_stream):
                    if j >= 0:
                        self.copy_stream.wait_event(self.done_ev[j])
                    self.ring[base:base + u["nbytes"]].copy_(self.host[ro:ro + u["nbytes"]], non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(self.copy_stream)
                views = unit_views(self.ring, u, base)
                with self.cv:
                    self.up_ev[i], self.views[i] = ev, views
                    self.cv.notify_all()
                if i == 0:
                    self.stats["first_copy_issued_at"] = time.perf_counter()
                if registered:
                    ev.synchronize()  # DMA finished before the reader may overwrite this host space
                self.reader.release(self.unit_ids[i])
        except BaseException as e:
            with self.cv:
                self.error = e
                self.cv.notify_all()
        finally:
            if registered:
                torch.cuda.cudart().cudaHostUnregister(self.reader.addr)
            if self.error is None:
                self.reader.free()  # all units copied: the host ring is no longer needed

    def get(self, i):
        t = time.perf_counter()
        with self.cv:
            while self.up_ev[i] is None:
                if self.error is not None:
                    raise self.error
                self.cv.wait()
        self.stats["compute_wait_s"] += time.perf_counter() - t
        if i == 0:
            self.stats["first_get_at"], self.stats["first_get_wait_s"] = time.perf_counter(), time.perf_counter() - t
        cur = torch.cuda.current_stream()
        cur.wait_event(self.up_ev[i])
        if self.profile:
            self.start_ev[i] = torch.cuda.Event(enable_timing=True)
            self.start_ev[i].record(cur)
        return self.views[i]

    def done(self, i):
        ev = torch.cuda.Event(enable_timing=self.profile)
        ev.record(torch.cuda.current_stream())
        with self.cv:
            self.done_ev[i] = ev
            self.views[i] = None
            self.cv.notify_all()

    def close(self):
        self.thread.join()
        if self.error is not None:
            raise self.error
        self.ring = None

    def report(self):
        """Per-block GPU time and idle gaps (needs profile=True and a finished pass)."""
        torch.cuda.synchronize()
        busy = [self.start_ev[i].elapsed_time(self.done_ev[i]) for i in range(len(self.units))]
        gaps = [self.done_ev[i - 1].elapsed_time(self.start_ev[i]) for i in range(1, len(self.units))]
        return busy, gaps
