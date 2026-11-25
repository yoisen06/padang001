# Progress

Work log of the project, one section per working session. Plan and pitfalls: `PLAN.md`. Commands: `README.md`.
The numbers used in the report are only those in `results/final/`; numbers below marked "dev" or "quick" are
intermediate checks.

```
[████████████████] All 4 sessions done
✔ Session 1  Setup + data + baseline sequential
✔ Session 2  Q2: threading, multiprocessing, priority & scheduling comparison
✔ Session 3  Q3: VRAM optimization  +  Q4: synchronization & failure handling
✔ Session 4  Final run, charts, block diagram, report, cover, GitHub
```

## Session 1 - done (2026-11-25)
- `.venv` with Python 3.13.7, torch 2.11.0+cu128, torchvision 0.26, nvidia-ml-py, pandas, matplotlib, psutil, tqdm.
  Weights cache is redirected to `D:\AoL OS\.cache` (`TORCH_HOME`); pip installed with `--no-cache-dir`.
- Dataset downloaded and extracted: 813 train / 180 test, 9 classes, no unreadable files.
  One low-resolution image flagged (`telur_balado (42).jpg`, 72x72) -> `results/data_issues.csv`.
- `prepare_data.py`: images cached as 224x224 uint8 tensors (`data/cache/train.pt` 117 MB, `test.pt` 26 MB).
  I/O finding (`results/io_benchmark.csv`): file read 0.22 s vs JPEG decode+resize 3.21 s for train (CPU-bound, not
  disk-bound); loading the cache is ~46x faster than read+decode.
- Reference models (5 epochs) in `data/models/`: ResNet-18 acc 0.917, MobileNetV3-Small acc 0.839.
- Finding: `cudnn.benchmark=True` cost ~14 s per new input shape (`results/cudnn_benchmark_diag.txt`).
  Disabling it cut the quick run from 59 s to 2 s. Material for Q3 (an optimization with a high setup cost).

## Session 2 - done (2026-11-25)
Code
- `scheduler.py`: policies FCFS / Priority / SJF (SJF burst = exponential averaging, alpha 0.5, stored in
  `results/<out>/bursts.json`, updated from sequential runs only). Executors: sequential, thread (ready queue +
  N worker threads, lock-protected result list, one CUDA stream per task), process (spawn, inbox queue per worker,
  shared outbox, poison-pill shutdown, dead-worker detection -> `worker_crashed` / `not_run`).
- `osprio.py`: with policy `priority`, task priority 0/1/2 -> process class ABOVE_NORMAL/NORMAL/BELOW_NORMAL,
  thread priority +1/0/-1, CUDA stream priority -1/0. Verified in `tasks.csv` (`os_priority`, `stream_priority`).
- `run_strategies.py` suites: `q2-gpu` (8 configs), `q2-cpu` (4 configs, smaller CPU workload), `q2` = both.
  Repeats are interleaved. `show_results.py` prints mean per strategy.
- Task set now has 5 tasks: 2 training (prio 2), 2 urgent inference (prio 0, one batch-size-1 "realtime"),
  1 offline inference (prio 1), so Priority and SJF give different orders.
- Fixes: `cuda_sync` waits only for the current stream; `release_gpu_memory()` clears cuBLAS workspaces
  (each new thread/stream kept ~30-150 MB otherwise); `append_csv` rewrites the header when columns are added;
  process-mode VRAM sampling starts before spawning so CUDA contexts are counted.

Dev results, 1 repeat each (`results/dev/`, produced with the session-2 code while the laptop was in use;
NOT the final numbers)
| GPU strategy | makespan | avg wait | high-prio turnaround | GPU VRAM delta |
|---|---|---|---|---|
| sequential FCFS | 21.8 s | 11.1 s | 16.6 s | 1662 MB |
| sequential Priority | 21.2 s | 6.6 s | 3.3 s | 1664 MB |
| sequential SJF | 21.5 s | 5.4 s | 3.4 s | 1656 MB |
| thread x5 FCFS | 19.4 s | 0 s | 14.8 s | 2920 MB |
| thread x5 Priority | 19.0 s | 0 s | 13.4 s | 2866 MB |
| thread x2 Priority | 19.5 s | 4.6 s | 8.2 s | 2446 MB |
| process x2 Priority | 21.2 s (+4.9 s startup) | 3.6 s | 4.8 s | 2439 MB |
| process x3 Priority | 21.2 s (+5.2 s startup) | 2.8 s | 9.0 s | 2529 MB |

| CPU strategy (smaller workload) | makespan | high-prio turnaround |
|---|---|---|
| sequential (6 torch threads) | 39.7 s | 31.6 s |
| thread x3 (2 torch threads each) | 35.0 s | 10.5 s |
| process x3 (2 torch threads each) | 34.9 s | 10.5 s |
| process x6 (1 torch thread each) | 49.1 s | 7.6 s |

Findings
- Scheduling theory holds: same makespan (non-preemptive, same total work), SJF gives the lowest average waiting
  time, Priority gives the lowest turnaround for urgent tasks (16.6 s -> 3.3 s).
- One GPU = one time-shared resource: concurrency only cut makespan ~11 %, while every task got slower
  (realtime inference 2.5 s alone -> 19.4 s with 5 threads). Peak VRAM with 5 threads reached ~3.8 of 4.1 GB.
  This motivated admission control (semaphore) and VRAM reduction in session 3.
- Priority inversion: in thread mode the urgent thread had the highest thread + stream priority but still waited,
  because every CUDA launch needs the Python GIL, a lock that ignores priority. Separate processes (no shared GIL)
  ran the same task in 6.9 s instead of 19 s.
- Process cost: ~5 s to spawn + import torch + create a CUDA context, and ~105 MB VRAM per worker context
  (session-2 warm-up; the final run measured 14-15 s and ~126 MB with the extended warm-up of session 3).
- CPU: 3 workers x 2 threads ~12 % faster than 1 x 6 threads; 6 x 1 thread was slower (49 s): oversubscription,
  6 model copies, cache/memory-bandwidth contention.
- CUDA stream priority only works inside one context; between processes the GPU time-slices whole contexts.

## Session 3 - done (2026-11-25)
Code
- `run_optimizations.py` (Q3): batch_size, precision (both archs), grad_mode, allocator, result_cache
  (FIFO/LRU/OPT simulation + real timing), feature_cache, concurrent_amp (fp32 / amp_all / amp_selective).
- `taskmanager.py` + `run_taskmanager.py` (Q4): `GpuAdmission` (priority-ordered condition variable =
  counting semaphore + VRAM budget, atomic acquire -> no hold-and-wait, oversize -> rejected),
  `run_with_oom_recovery` (halve batch, then CPU), `InferenceServer` (bounded queue producer/consumer, dynamic
  batching, decode + validate input, fp16 -> fp32 retry on non-finite output, CPU lane with BoundedSemaphore(1),
  Lock on shared results), process supervisor (`respawn=True` in `scheduler.run_processes`).
- `tasks.py`: `validate_batch` (shape / finite / label range; bad labels on the GPU would kill the CUDA context),
  `fault` injection (`corrupt_batch`, `nan_loss`, `crash`), statuses `ok_with_skips`, `invalid_data`;
  evaluation uses the task batch size (needed for OOM recovery).
- `common.warmup` now loads fp32+fp16 forward/backward kernels of both models (lazy CUDA module loading made the
  first AMP run look 5x slower). Process `startup_s` therefore includes this warm-up.

Quick-mode findings (small subsets; the final numbers are in `results/final`)
- grad_mode: autograd without a guard 1384 MB vs no_grad / inference_mode 224 MB (graph retention = leak).
- allocator: cached reuse 244 us vs empty_cache-every-time 1529 us per 32 MB allocation (1 vs 50 cudaMalloc).
- cache policies: OPT > LRU > FIFO hit ratio at every size (Zipf requests); LRU-32 halves GPU inferences.
- AMP: ResNet-18 faster and smaller; MobileNetV3 (depthwise convs) much SLOWER in fp16 here -> selective AMP.
- admission: unguarded 2402 MB vs budget 1816 MB; urgent turnaround 1.25 s -> 0.66 s; oversize task rejected.
- OOM: cap 750 MB -> bs 128/64/32 OOM, 16 ok; cap 150 MB -> all GPU attempts OOM -> CPU ok.
- server: 0 lost requests; corrupt/invalid inputs flagged; fp16 overflow recovered by fp32; batching 16 vs 1:
  throughput +35 %, p50 latency 204 -> 68 ms.
- supervisor: crashed worker (exit code 3) detected and respawned; corrupt batch skipped; NaN loss flagged.

## Session 4 - done (2026-11-25)
- `run_final.ps1` ran 17:13-17:42 on the idle laptop, every step exit 0: Q2 36 runs (18.5 min), Q3 x3 (7.2 min),
  Q4 (2.5 min), charts. GPU memory used before the run: 692 MiB (desktop).
- Outputs: `results/final/*.csv`, `results/final/charts/*.png` (12 charts), `results/final/report_tables.md`,
  `report/block_diagram.png`, `report/report.md`.
- Cover + formatting: `src/build_docx.py` (logo `report/binus_logo.png`, team names/NIM, A4, Times New Roman 12,
  1.5 spacing, page numbers, bordered tables) -> `report/report.docx`, 26 pages, checked visually via Word -> PDF.
- Pushed to the private repo https://github.com/yoisen06/padang001 (branch `main`) as
  `yoisen06 <178902229+yoisen06@users.noreply.github.com>` (repo-local git config only). Not in the repository:
  `.venv/`, `data/` (dataset, tensor cache, reference models), `.cache/`, `results/quick/` (see `.gitignore`).
- Remaining for the team: class, lecturer and submission date on the cover (`[isi di sini]`), read and adapt the
  wording, check the references, check the course's format rules and AI-use policy, understand the code for Q&A.
