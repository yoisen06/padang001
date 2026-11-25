# AoL Operating Systems - Plan

## Decisions
| Item | Decision |
|---|---|
| Project folder | `D:\AoL OS` (everything: code, venv, data, results, report) |
| Machine | Local laptop: RTX 3050 Laptop 4 GB (≈1.1 GB used by Windows desktop), i5-11400H 6C/12T, 24 GB RAM, Windows 11 (WDDM driver) |
| Dataset | `fahmindra/padang-cuisine` (Hugging Face): 813 train / 180 test, 9 classes, ODbL |
| Framework / models | PyTorch 2.11 (CUDA 12.8), ResNet-18 + MobileNetV3-Small, ImageNet-pretrained, fine-tuned |
| Report topic | (c) Concurrency |
| Report | English, Markdown draft (later moved to Word) |
| Scope | Code + report draft |

## Sessions
| Session | Content |
|---|---|
| 1 | Setup, data cache, reference models, task definitions, sequential baseline |
| 2 | Q2: threading (concurrent, shared GPU), multiprocessing (parallel, GPU + CPU), priority, scheduling comparison FCFS / Priority / SJF, VRAM + time measurement |
| 3 | Q3: VRAM optimization (batch size, AMP, inference_mode, empty_cache, cache/avoid recomputation). Q4: queue / semaphore / lock, failure handling (OOM -> smaller batch -> CPU fallback, corrupt input flag) |
| 4 | Final run of all experiments in one go, charts, block diagram, Q1 write-up, report draft |

## Rubric mapping
| Rubric | Where |
|---|---|
| 1.2 (10%) components & interrelationship | Q1 section + block diagram, backed by measured I/O vs decode vs GPU time |
| 2.2 (35%) apply OS design strategy to measure performance | Scheduling comparison (FCFS/Priority/SJF: waiting & turnaround time), concurrency vs parallelism, memory strategies measured in MB and seconds |
| 3.2 (15%) fundamental design in modern OS | Windows/Linux schedulers, WDDM GPU scheduling, PyTorch caching allocator vs OS allocators, page cache vs dataset cache |
| 4.2 (40%) working code | `src/` scripts, quick mode + final mode, results CSV |

## Windows pitfalls (must keep in mind)
- Multiprocessing on Windows uses `spawn`: worker functions must live in `.py` modules and scripts need `if __name__ == "__main__"`. No CUDA tensors may be passed between processes; each worker creates its own CUDA context (~300-500 MB VRAM each).
- `nvidia-smi` shows `N/A` for per-process VRAM under WDDM. Use `torch.cuda.max_memory_allocated()` per process and NVML device-wide sampling (`common.VramSampler`) for the combined footprint.
- WDDM can spill VRAM into shared system memory instead of raising OOM. To demonstrate OOM, cap memory with `torch.cuda.set_per_process_memory_fraction()`.
- `cudnn.benchmark=True` costs ~14 s per new input shape here (see `results/cudnn_benchmark_diag.txt`), so it is disabled.
- Measurements for the report must all come from the same final run (session 4), with Chrome/Discord/games closed and charger plugged in.
- Report claims must be backed by our own measurements or real references (OS textbooks, PyTorch/NVIDIA docs). Do not invent sources.
