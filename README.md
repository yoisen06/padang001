# AoL Operating Systems - Concurrent vs Parallel AI Workloads on a Shared GPU

Padang cuisine image classification (PyTorch) used as the AI workload to study how the operating
system and the CUDA runtime schedule tasks, share memory and handle failures.

**Team:** Muhammad Fatih Rizki Herianto (2802539135), Winsen Cristiano Sun (2802402483),
Raihan Satya Natha Hamzah (2802468113)

## Deliverables
- `report/report.docx` - report with cover page (also `report/report.md`)
- `report/block_diagram.png` - Q1 block diagram
- `results/final/` - final measurements (CSV), logs, `charts/`, `report_tables.md`
- `src/` - all code; `run_final.ps1` reruns every measurement (~28 min) and the charts

## Setup after cloning (Windows, NVIDIA GPU)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128

# dataset (120 MB) from https://huggingface.co/datasets/fahmindra/padang-cuisine
mkdir data
curl.exe -L -o data\train.zip https://huggingface.co/datasets/fahmindra/padang-cuisine/resolve/main/data/train.zip
curl.exe -L -o data\test.zip  https://huggingface.co/datasets/fahmindra/padang-cuisine/resolve/main/data/test.zip
Expand-Archive data\train.zip data\raw
Expand-Archive data\test.zip  data\raw

$py = ".\.venv\Scripts\python.exe"
& $py src\prepare_data.py        # decode + resize once -> data\cache\*.pt, I/O benchmark
& $py src\train_reference.py     # reference models used by the inference tasks (~25 s)
```
`.venv/`, `data/` and the downloaded weights (`.cache/`) are not in the repository; the steps above
recreate them. Without a GPU the code runs on the CPU (`--device cpu` for `run_strategies.py`).

## Run
```powershell
# quick smoke tests (seconds to a few minutes)
& $py src\run_strategies.py --suite q2-gpu --quick --out quick
& $py src\run_optimizations.py --quick --out quick
& $py src\run_taskmanager.py --quick --out quick

# full measurements used in the report (close other apps, plug in the charger)
powershell -ExecutionPolicy Bypass -File .\run_final.ps1

# single strategy, summary, figures, report
& $py src\run_strategies.py --executor thread --policy priority --slots 2
& $py src\show_results.py final
& $py src\draw_diagram.py
& $py src\build_docx.py          # report.md -> report.docx (cover, formatting)
```
Executors: `sequential`, `thread` (concurrent, one process / one CUDA context), `process`
(parallel, spawn, one CUDA context per worker). Policies: `fcfs`, `priority`, `sjf`.

## Layout
| Path | Content |
|---|---|
| `src/common.py` | paths, data loading, model building, VRAM sampler (NVML), memory release, warm-up |
| `src/tasks.py` | task definitions (`TaskSpec`), `run_task()`, input validation, fault injection |
| `src/metrics.py` | waiting / turnaround / makespan metrics |
| `src/osprio.py` | task priority -> Windows process/thread priority, CUDA stream priority |
| `src/scheduler.py` | FCFS / Priority / SJF policies, sequential / thread / process executors, supervisor |
| `src/run_strategies.py` | Q2 experiments (`q2-gpu`, `q2-cpu`, `q2` suites) |
| `src/run_optimizations.py` | Q3 experiments |
| `src/taskmanager.py` | Q4: admission semaphore, OOM recovery, producer-consumer inference server |
| `src/run_taskmanager.py` | Q4 experiments |
| `src/prepare_data.py` | data cache + I/O benchmark + bad-file flags |
| `src/train_reference.py` | trains reference models for inference |
| `src/diag_cudnn.py` | diagnostic for cuDNN autotuning cost |
| `src/show_results.py` | summary table per strategy |
| `src/make_charts.py` | charts + `report_tables.md` |
| `src/draw_diagram.py` | block diagram -> `report/block_diagram.png` |
| `src/build_docx.py` | builds `report/report.docx` from `report/report.md` |
| `PLAN.md` | project decisions, rubric mapping, Windows pitfalls |
| `PROGRESS.md` | work log per session: what was built, bugs fixed, intermediate findings |
| `results/final/` | measurements used in the report |
| `results/dev/` | early full-size trial run (session 2 code, 1 repeat); not used in the report |
