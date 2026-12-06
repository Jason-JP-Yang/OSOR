# Performance measurement tools (`tools/perf/`)

Windows-only helpers used to measure OSOR-FLUX runs on the RTX 4060 laptop.
Run from `osor-fluxfill/` with the repo venv. `monitor20.py` and
`monitor_run.py` contain the dGPU adapter LUID (`0x00f8f6fa`) and disk name
(`0 C: D:`) of that laptop; change them for another machine.

| File | Purpose |
|---|---|
| `monitor20.py` | Current monitor. Runs a command and samples every 50 ms (20 Hz): system CPU, process-tree CPU (cores), process working set / private memory, system RAM, disk active time, GPU 3D-or-compute / Copy engine utilisation (CUDA work shows on 3D, Vulkan on compute engines), dedicated and shared VRAM (Windows PDH counters via ctypes), plus nvidia-smi every 100 ms. Writes `samples.csv`, `nvsmi.csv`, `log.txt` (timestamped command output). |
| `figure.py` | Renders a `monitor20.py` run as the English report figure: 7 stacked panels on one time axis, area fills in a validated colour-blind-safe palette, peak markers, dashed phase dividers with labels, per-phase table; also writes `<figure>_phases.csv`. Knows the phase markers of `portable/osor.exe`, `fast/osor_fast.py`, `scripts/inference_enhance_lowvram.py` and `scripts/inference_enhance.py` (including a run that fails with CUDA out of memory). The GPU memory panel shows dedicated VRAM and shared GPU memory. |
| `compare_runs.py` | One-page comparison of the four runtimes (the portable one on Vulkan and on the CPU) on `outputs/example_case01`: input, mask, each result, difference image, launch-to-exit bars and a table of RAM / VRAM / shared GPU memory peaks and output agreement; also writes `comparison.csv`. |
| `disk_bench.py` | Read throughput of a large file: unbuffered 1/4/8 threads vs buffered. Used to size `fast/stream_io.py`. |
| `exit_bench.py` | Exit/teardown latency of a CUDA process with large host and GPU allocations: `os._exit` vs `TerminateProcess` vs freeing first. Showed that freeing memory before exiting cuts exit from ~1.5 s to ~0.1 s. |
| `breakdown.py` | Builds the low-VRAM engine and times VAE encode / DiT / VAE decode, measures pageable host-to-device bandwidth and the RAM taken by fp8 weights. |
| `monitor_run.py` | Legacy monitor (0.25 s psutil + nvidia-smi, ~1.3 s GPU counters) used for the first two runs. |
| `gpu_counters.ps1` | Legacy: PowerShell `Get-Counter` loop started by `monitor_run.py`. |
| `analyze.py` | Legacy: per-phase summary of a `monitor_run.py` directory. |

Example:

```powershell
..\.venv\Scripts\python.exe tools\perf\monitor20.py outputs\example_case01\perf_fast -- ..\.venv\Scripts\python.exe fast\osor_fast.py -i ..\assets\example\image-case01.png -m ..\assets\example\image-case01-mask.png -o outputs\example_case01\fast --save_alpha
..\.venv\Scripts\python.exe tools\perf\figure.py outputs\example_case01\perf_fast outputs\example_case01\perf_fast\resource_usage.png "subtitle text"
```
