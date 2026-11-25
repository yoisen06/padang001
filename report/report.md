# Concurrency in Modern Operating Systems: Scheduling, Synchronizing and Protecting AI Workloads on a Shared GPU

**Course:** Operating Systems - Assessment of Learning (AoL)

**Topic:** (c) Concurrency

**Class:** [isi di sini] | **Lecturer:** [isi di sini] | **Submission date:** [isi di sini]

| Name | Student ID |
|---|---|
| Muhammad Fatih Rizki Herianto | 2802539135 |
| Winsen Cristiano Sun | 2802402483 |
| Raihan Satya Natha Hamzah | 2802468113 |

> Every number in this report comes from `results/final/` (measured on the team laptop) unless stated
> otherwise.

---

## Table of Contents

1. [Background](#1-background)
2. [Literature Review](#2-literature-review)
   - 2.1 Processes, threads, concurrency and parallelism
   - 2.2 CPU scheduling
   - 2.3 Synchronization
   - 2.4 Deadlock and priority inversion
   - 2.5 Memory management relevant to concurrency
   - 2.6 From fundamental theory to modern systems
3. [Weakness](#3-weakness)
4. [Proposed Solution](#4-proposed-solution)
5. [Case Study](#5-case-study)
   - 5.1 Setup: dataset, models, framework, hardware
   - 5.2 Q1 - OS components and block diagram
   - 5.3 Q2 - Concurrent vs parallel execution, priority and scheduling
   - 5.4 Q3 - Reducing VRAM and avoiding redundant computation
   - 5.5 Q4 - Task management and failure handling
6. [Conclusion](#6-conclusion)
7. [References](#7-references)
8. [Appendix: how to reproduce](#8-appendix-how-to-reproduce)

---

## 1. Background

Modern applications rarely do one thing at a time. A machine-learning service on a single laptop or
server may be training a model in the background, answering latency-sensitive inference requests, and
preprocessing data from disk, all at once. The operating system (OS) has to share a small number of
resources between these activities: CPU cores, main memory, the storage device and, more and more
often, a GPU with its own private memory (VRAM).

*Concurrency* is the OS's answer to this problem: several activities make progress during overlapping
periods of time, either by interleaving on one resource (time-sharing) or by running truly at the same
moment on several resources (*parallelism*). The ideas behind it are old (processes, threads, CPU
scheduling, semaphores, monitors, deadlock theory), but the environment has changed. A GPU is a
separate processor with its own scheduler and memory, reached through a user-space runtime (CUDA), a
user-mode driver and a kernel-mode driver. Python, the dominant language for AI, adds a global
interpreter lock (GIL) between the program's threads and every one of those layers.

This report studies concurrency through a concrete case: several AI tasks (fine-tuning and inference of
image classifiers on the *padang-cuisine* dataset) share one RTX 3050 Laptop GPU with 4 GB of VRAM. We
implement and measure sequential, concurrent (threads) and parallel (processes) execution; classic
scheduling policies (FCFS, Priority, SJF); synchronization with queues, locks and semaphores; and
failure handling for out-of-memory errors, corrupt input and crashing workers. The goal is to show,
with our own measurements, how fundamental OS designs reappear in a modern AI stack, where they fall
short, and how they can be adapted.

## 2. Literature Review

### 2.1 Processes, threads, concurrency and parallelism

A **process** is a program in execution with its own address space, open files and other resources; a
**thread** is a unit of CPU scheduling that lives inside a process and shares its address space with
the other threads of the same process [1][2]. Threads are cheaper to create and to switch between, and
communicate through shared memory; processes are isolated, so a fault in one does not corrupt another,
but they must communicate through inter-process communication (pipes, queues, shared memory) [1][3].

*Concurrency* means that the lifetimes of several activities overlap; *parallelism* means that they
execute at the same instant on different hardware units [2]. On one CPU core, threads are concurrent
but not parallel. Amdahl's argument applies: the speed-up of a parallel program is limited by the part
that remains serial, and in practice also by contention for shared resources (memory bandwidth, caches,
a single GPU, or a lock).

### 2.2 CPU scheduling

The short-term scheduler chooses which ready thread runs next. Classic textbook policies [1][3]:

| Policy | Rule | Known property |
|---|---|---|
| FCFS | run in arrival order | simple; short jobs wait behind long ones (convoy effect) |
| SJF | shortest next CPU burst first | minimal average waiting time for a given set of jobs; needs a burst prediction |
| Priority | highest priority first | low-priority jobs can starve; aging fixes this |
| Round Robin | time quantum, then preempt | good response time; overhead grows as the quantum shrinks |

Because the length of the next burst is not known, SJF predicts it with *exponential averaging*:
τₙ₊₁ = α·tₙ + (1 − α)·τₙ, where tₙ is the last measured burst [1].
Scheduling quality is measured with **waiting time** (time spent in the ready queue), **turnaround time**
(submission to completion), **response time**, **throughput** and the total time to finish a batch
(**makespan**).

Production schedulers combine these ideas. Windows uses 32 priority levels, priority classes for
processes and relative priorities for threads, and always runs the highest-priority ready thread,
preempting lower ones [12]. Linux replaced its O(1) scheduler with the Completely Fair Scheduler and,
since kernel 6.6, with EEVDF (Earliest Eligible Virtual Deadline First), which keeps proportional
fairness while giving latency-sensitive tasks earlier virtual deadlines [14].

### 2.3 Synchronization

When threads share data, a **race condition** occurs if the result depends on the interleaving. Code
that touches shared data is a **critical section** and must be protected so that mutual exclusion,
progress and bounded waiting hold [1]. The basic tools are:

- **Locks (mutexes)**: one holder at a time.
- **Semaphores** (Dijkstra [4]): an integer counter with atomic `wait`/`signal`; a *counting* semaphore
  limits how many threads may use a pool of identical resources at the same time.
- **Monitors and condition variables** (Hoare [5]): a lock plus queues of waiting threads; a thread
  waits until a condition on shared state becomes true. Any semaphore can be built from a monitor and
  vice versa.
- **Bounded buffer (producer-consumer)**: producers block when the buffer is full and consumers block
  when it is empty. This is the textbook pattern behind pipes, I/O queues and job queues.

### 2.4 Deadlock and priority inversion

A deadlock is possible only if four conditions hold together: mutual exclusion, **hold-and-wait**, no
preemption and circular wait (Coffman et al. [6]). Prevention breaks one of them; for example,
requesting all needed resources in one atomic step removes hold-and-wait. Avoidance (Banker's
algorithm) admits a request only if the system stays in a safe state [1].

**Priority inversion** happens when a high-priority thread waits for a resource held by a lower-priority
thread, while medium-priority work keeps the low-priority holder from running. The standard fixes are
priority inheritance and the priority ceiling protocol (Sha, Rajkumar and Lehoczky [7]).

### 2.5 Memory management relevant to concurrency

Concurrent tasks compete for memory as well as for the CPU. The OS uses virtual memory and paging, and
controls the number of active processes (load control) so that the sum of their **working sets** fits in
physical memory; otherwise the system thrashes (Denning [8]). When something must be evicted, the
choice is made by a **replacement policy**: FIFO, LRU, or Belady's optimal policy OPT, which evicts the
page used farthest in the future and is therefore a lower bound that real policies can only approach [9].
User-space allocators (for example `malloc`) keep free lists, so that freed blocks are reused without a
system call each time. Pages used for device DMA must be **pinned** (page-locked) so that the OS does not
move them during the transfer [1][10].

### 2.6 From fundamental theory to modern systems

The same ideas appear, adapted, in today's GPU and AI software:

| Fundamental design | Modern adaptation |
|---|---|
| Process/thread, context | CUDA *context* per process (its own GPU address space); CUDA *streams* are ordered queues of GPU work, similar to threads of execution on the device [10][11] |
| Priority scheduling | CUDA stream priorities: the GPU picks work from high-priority streams first [10]. Windows WDDM schedules GPU contexts of all processes; hardware-accelerated GPU scheduling moves this to a scheduler on the GPU itself [13] |
| Time-sharing vs space-sharing | Contexts of different processes are time-sliced on the GPU; NVIDIA MPS lets several processes share the GPU at the same time, and MIG partitions one GPU into isolated instances on data-centre GPUs [17][18] |
| `malloc` free lists | PyTorch's *caching allocator* keeps freed VRAM blocks for reuse and only calls `cudaMalloc` on a miss; `empty_cache()` returns cached blocks to the driver [11] |
| Paging | vLLM's PagedAttention stores the attention KV-cache in fixed-size blocks with a block table, the same idea as page tables, to cut fragmentation in LLM serving [19] |
| Bounded buffer, batching | Model-serving systems queue requests and batch them dynamically to trade latency for throughput, and cache results (Clipper [20]) |
| Global kernel lock (old UNIX/Linux BKL) | Python's GIL serializes the bytecode of all threads in one process; PEP 703 makes it optional in a free-threaded CPython build [16] |
| Numeric representation | Mixed-precision training stores activations and does most maths in float16 to save memory and time, keeping float32 master weights and loss scaling for safety [15] |

## 3. Weakness

The fundamental mechanisms work, but our measurements (section 5) expose six weaknesses when they are
applied to a modern CPU + GPU AI stack. Each one is tied to a measured symptom.

**W1. Priority is not end-to-end (priority inversion).** OS priorities only control the CPU. With five
threads in one process, the urgent inference thread had the highest Windows thread priority *and* a
high-priority CUDA stream, yet its turnaround was 12.8 s against 14.0 s without priorities (only -8 %),
and 3.3 s when it ran alone first. The reason is the GIL: every PyTorch call, and therefore every
kernel launch, needs one process-wide lock that is granted without regard to priority. This is
classic priority inversion (section 2.4) one layer above the kernel. The batch-size-1 real-time task,
which is launch-bound, was slowed 7.9× (2.3 s → 18.5 s).

**W2. One GPU is one time-shared resource with no isolation.** Running all five tasks at once reduced
the makespan only from 21.1 s to 18.5 s (-12 %), while every individual task became 1.8-7.9× slower.
Processes were worse for throughput (24.7 s with 2 workers) because the GPU time-slices whole contexts
of different processes and the tasks duplicated work across contexts. The GPU scheduler does not know
which task is urgent.

**W3. Memory is shared without per-task limits, and usage is hard to see.** Five concurrent threads
pushed device memory to 3.75 GB of 4.1 GB (91 %), close to the limit. Under WDDM, a process that
exceeds VRAM may be silently spilled to system RAM instead of failing, and `nvidia-smi` reports `N/A`
for per-process usage. Inside PyTorch, the caching allocator kept 1,256 MB *reserved* after a task
although only 17 MB was still *allocated*; other processes cannot use that memory until it is released.

**W4. Isolation by processes is expensive.** Each worker process took 14-15 s to start (spawn, import
PyTorch, create the CUDA context, load kernels; 4-5 s even without the GPU) and its CUDA context alone
used about 126 MB of VRAM.

**W5. Failures spread.** In one process, all threads share one CUDA context, so a device-side assert
(for example from an out-of-range label) kills the GPU state of every thread. Out-of-memory in one task
can make co-running tasks fail too. Numeric failures (NaN loss, float16 overflow) do not raise
exceptions at all; they silently produce invalid results.

**W6. More parallelism is not always faster.** On the CPU, 3 workers × 2 PyTorch threads were 7-8 %
faster than sequential, but 6 workers × 1 thread were 26 % *slower* (47.5 s vs 37.8 s): six model copies
compete for caches and memory bandwidth, and per-process overhead grows.

## 4. Proposed Solution

Each solution below was implemented in `src/` and measured in section 5.

| Weakness | Solution (OS concept it adapts) | Measured effect |
|---|---|---|
| W1 priority inversion | Decide priority where the scarce resource is acquired: a priority-ordered ready queue plus a priority-aware admission gate in front of the GPU (*priority scheduling, priority ceiling idea*); run latency-critical tasks in a separate process so they do not share the GIL (*isolation*) | urgent turnaround 16.0 s (FCFS) → 3.3 s (Priority); 2 threads 7.2 s vs 2 processes 3.8 s; real-time task 12.1 s → 3.9 s |
| W2 no GPU isolation | Limit how many tasks share the GPU (counting semaphore, 2 slots) instead of letting all run (*load control / multiprogramming level*) | urgent turnaround 12.8 s → 7.4 s with the same makespan |
| W3 unbounded memory | `GpuAdmission`: each task declares a VRAM estimate from a profiling run; tasks are admitted only while the sum fits a budget (*working-set based load control*); slot and memory are taken in one atomic step (*no hold-and-wait → no deadlock*); a task larger than the budget is rejected immediately (*Banker's-style safety check*). Release allocator caches between tasks | peak extra VRAM 2,924 MB → 2,034 MB (budget 2,000 MB), makespan unchanged; oversize task rejected, no deadlock |
| W3 footprint | Reduce each task's working set: smaller batch, mixed precision where it helps, `inference_mode`, result and feature caching | AMP (5 threads) 2,883 MB → 1,641 MB; `inference_mode` 2,063 MB → 224 MB; LRU result cache 2.4× faster |
| W4 process cost | Keep a pool of long-lived workers (spawn once, reuse) and use processes only where isolation matters; in production, NVIDIA MPS/MIG give hardware sharing or partitioning without one context per task [17][18] | start-up is paid once per worker, not per task |
| W5 failure spread | Validate inputs on the host before the GPU; check outputs (finite loss/logits) and retry fp16 → fp32; OOM → release memory, halve batch, retry, then CPU fallback; a supervisor respawns crashed worker processes (*fault isolation, watchdog/init*) | 400/400 requests answered, all 19 malformed inputs rejected with an error flag, all 5 float16 overflows recovered in fp32; OOM recovered at batch 16 or on the CPU; crashed worker detected and respawned |
| W6 oversubscription | Size the number of workers and PyTorch threads to the physical cores (workers × threads = 6) | 3 × 2 threads: 35.1 s vs 6 × 1: 47.5 s |

A further option, not tested here because it is experimental: the free-threaded CPython build
(PEP 703 [16]), available since Python 3.13, removes the GIL and would remove the cause of W1 for
threads. Hardware-accelerated GPU scheduling [13] and CUDA Graphs (one launch for many kernels, so less
time holding the GIL) are other ways to reduce W1/W2.

## 5. Case Study

### 5.1 Setup: dataset, models, framework, hardware

| Item | Choice |
|---|---|
| Dataset | *padang-cuisine* [24] (Hugging Face, ODbL): 993 images of 9 Padang dishes (ayam goreng, ayam pop, daging rendang, dendeng batokok, gulai ikan, gulai tambusu, gulai tunjang, telur balado, telur dadar); 813 train / 180 test. One image is only 72×72 px and is flagged in `results/data_issues.csv` |
| Modality / task | image classification |
| Framework | PyTorch 2.11 [23] + torchvision 0.26, CUDA 12.8 runtime |
| Models | ResNet-18 [21] and MobileNetV3-Small [22], ImageNet-pretrained, fine-tuned. Reference models (5 epochs): ResNet-18 accuracy 0.917, MobileNetV3-Small 0.839 on the 180 test images |
| Hardware | Laptop: Intel i5-11400H (6 cores / 12 threads), 24 GB RAM, NVIDIA RTX 3050 Laptop GPU 4 GB (about 0.9-1.1 GB already used by the Windows desktop), dataset on a SATA SSD |
| OS | Windows 11, NVIDIA driver in WDDM mode, Python 3.13.7 |

**Workload.** Five tasks with different priorities are submitted together (all arrive at t = 0):

| Task | Kind | Model | Size | Priority |
|---|---|---|---|---|
| `train_resnet18` | fine-tuning | ResNet-18 | 3 epochs, batch 32 | 2 (background) |
| `train_mobilenet` | fine-tuning | MobileNetV3 | 3 epochs, batch 32 | 2 (background) |
| `infer_batch_resnet18` | batch inference | ResNet-18 | 10 passes over test set, batch 32 | 0 (urgent) |
| `infer_realtime_mobilenet` | per-image inference | MobileNetV3 | 2 passes, batch 1 | 0 (urgent) |
| `infer_offline_resnet18` | offline inference | ResNet-18 | 20 passes, batch 64 | 1 (normal) |

For the CPU experiments, a smaller version of the same task set is used (training on 256 images for one
epoch), because training on the CPU is roughly 10-20× slower.

### 5.2 Q1 - Operating-system components and their interrelationship

![Block diagram](block_diagram.png)

*Figure 1. Path of an AI task from a Python thread to the GPU (`src/draw_diagram.py`). Numbers refer to
the flows below.*

Running one training step touches every major OS subsystem, and they depend on each other:

1. **I/O management (flows 1-2).** A worker thread opens and reads the JPEG files. The read is a system
   call handled by the I/O manager and the NTFS file-system driver; the SSD transfers the blocks into
   RAM by DMA and the OS keeps them in its page cache, so a second read does not touch the disk. We
   measured that reading all 813 training files took only **0.22 s**, while decoding and resizing them
   took **3.21 s** of CPU time: data loading is CPU-bound, not disk-bound, on this machine
   (`results/io_benchmark.csv`, chart `io_benchmark.png`).
2. **CPU scheduling (flow 3).** Decoding, Python code and every CUDA launch run on CPU threads that the
   Windows dispatcher schedules by priority. In our code, task priority is mapped to the process
   priority class (`ABOVE_NORMAL` / `NORMAL` / `BELOW_NORMAL`) and to thread priority (`src/osprio.py`).
3. **Memory management (flows 4 and 7).** Tensors in RAM live in the process's virtual address space.
   For fast transfers to the GPU we *pin* them (page-locked memory), so that the memory manager cannot
   page them out while the GPU's DMA engine copies them. VRAM is a second, separate memory: PyTorch's
   caching allocator requests it from the CUDA driver (`cudaMalloc`), which goes through the WDDM video
   memory manager (VidMm).
4. **GPU runtime and driver (flows 5-6, 8-9).** PyTorch calls the CUDA runtime, which, through the
   user-mode driver, writes command buffers (copies and kernel launches) into a *stream*. The kernel-mode
   driver submits them; the WDDM GPU scheduler time-slices the contexts of all processes; the GPU's SMs
   execute the kernels; and the copy engine moves data over PCIe.
5. **Synchronization inside the process (flow 10).** All threads of one Python process take the GIL
   before running Python code or launching a CUDA operation. This lock sits *above* the OS scheduler
   and ignores OS priorities, which is the root of weakness W1.

**How they interact.** The components form one pipeline, so the slowest stage limits throughput and
contention in one stage shows up in another. CPU scheduling decides when the GPU receives work (a
starved launching thread leaves the GPU idle). Memory management decides whether a transfer can be
done by DMA (pinned pages) and whether a task fits in VRAM at all. I/O feeds the pipeline, and the
measured cost of decoding showed that the CPU, not the disk, had to be relieved; we did this with a
one-time tensor cache (0.073 s to load instead of 3.44 s, 47× faster). The same "measure, find the
bottleneck stage, then act" method drives the rest of this report.

### 5.3 Q2 - Concurrent vs parallel execution, priority and scheduling

**Implementation (`src/scheduler.py`, `src/osprio.py`, `src/run_strategies.py`).** One dispatcher runs
the same five tasks with three executors and three policies:

- **sequential**: one thread, one task at a time (baseline);
- **thread (concurrency)**: *N* worker threads in one process share one CUDA context, each task on its
  own CUDA stream;
- **process (parallelism)**: *N* worker processes created with the `spawn` start method [25] (the only
  method on Windows), each with its
  own interpreter, CUDA context and memory allocator, connected by queues. The parallel CPU variant uses
  physical cores / *N* PyTorch threads per worker. Data parallelism across GPUs is not possible with one
  GPU, so CPU parallelism is used as allowed by the brief.
- **Policies:** FCFS (submission order), Priority (lowest number first, plus OS and stream priority
  while running), SJF (predicted burst).

Excerpt - SJF burst prediction with exponential averaging, exactly the textbook formula:

```python
def update(self, results, profile):
    for r in results:
        key = f"{profile}|{r['name']}"
        old = self.table.get(key)
        self.table[key] = round(r["duration_s"] if old is None
                                else self.alpha * r["duration_s"] + (1 - self.alpha) * old, 4)

def order_tasks(tasks, policy, predictor, profile):
    if policy == "fcfs":
        return list(tasks)
    if policy == "priority":
        return sorted(tasks, key=lambda t: t.priority)        # stable: FCFS among equal priority
    if policy == "sjf":
        return sorted(tasks, key=lambda t: predictor.predict(t, profile))
```

*Relation to OS concepts:* the dispatcher is a non-preemptive short-term scheduler. All tasks arrive at
t = 0, so waiting time = start time and turnaround = finish time. The burst table is updated after each
sequential run, like the CPU scheduler updating τ after every CPU burst.

Excerpt - mapping task priority to three different schedulers:

```python
_WIN_CLASS = {0: "ABOVE_NORMAL_PRIORITY_CLASS", 1: "NORMAL_PRIORITY_CLASS", 2: "BELOW_NORMAL_PRIORITY_CLASS"}

def set_process_priority(priority):            # Windows dispatcher: whole process
    proc.nice(getattr(psutil, _WIN_CLASS[_level(priority)]))

def set_thread_priority(priority):             # Windows dispatcher: one thread
    kernel32.SetThreadPriority(kernel32.GetCurrentThread(), _WIN_THREAD[_level(priority)])

def make_stream(priority, device):             # GPU: which queued kernels run first
    return torch.cuda.Stream(device=device, priority=-1 if _level(priority) == 0 else 0)
```

*Relation to OS concepts:* priority classes and thread priorities are the Windows implementation of
priority scheduling [12]. A CUDA stream is a FIFO queue of GPU work; stream priority is the GPU-side
counterpart. Only "above normal" is used, never "high"/"realtime", so the desktop cannot be starved.

Excerpt - process workers communicate only through queues (no shared CUDA state across processes):

```python
def _process_worker(wid, device_name, torch_threads, use_os_priority, inbox, outbox):
    torch.set_num_threads(torch_threads)          # avoid CPU oversubscription
    device = get_device(device_name)              # creates this process's own CUDA context
    data = _load_data(device); warmup(device)
    outbox.put(("ready", wid, {"pid": os.getpid(), ...}))
    while (spec := inbox.get()) is not None:      # None = poison pill -> exit
        prio = set_process_priority(spec.priority) if use_os_priority else "default"
        r = run_task(spec, device, data, bar_position=wid)
        outbox.put(("result", wid, r))
```

**Measurements.** Every configuration was run 3 times, interleaved, on the idle laptop
(`results/final/summary.csv`, `tasks.csv`). "Peak extra VRAM" is the NVML device-wide peak minus the
usage before the batch (≈ 0.8-0.9 GB used by Windows), so it includes CUDA contexts.

![Scheduling policies](../results/final/charts/q2_scheduling_policies.png)

| GPU strategy | Makespan (s) | Avg waiting (s) | Avg turnaround (s) | Urgent turnaround (s) | Peak extra VRAM (MB) |
|---|---|---|---|---|---|
| sequential FCFS | 21.12 ± 0.70 | 10.79 | 15.01 | 15.97 | 1,271 |
| sequential Priority | 20.79 ± 0.61 | 6.53 | 10.68 | **3.30** | 1,273 |
| sequential SJF | 20.90 ± 0.56 | **5.25** | **9.43** | 3.32 | 1,272 |
| thread ×5, FCFS | 18.50 ± 0.76 | 0 | 14.54 | 13.96 | 2,881 |
| thread ×5, Priority | **18.38** ± 0.85 | 0 | 14.35 | 12.84 | 2,863 |
| thread ×2, Priority | 18.78 ± 0.61 | 4.16 | 11.13 | 7.20 | 2,050 |
| process ×2, Priority | 24.72 ± 0.29 | 4.25 | 13.75 | 3.80 | 2,176 |
| process ×3, Priority | 23.22 ± 0.42 | 2.65 | 13.39 | 6.61 | 2,864 |

Process start-up (spawn + import + CUDA context + kernel warm-up) took 14.1-15.5 s and is not included
in the makespan; each process's CUDA context used ≈126 MB of VRAM.

![GPU strategies](../results/final/charts/q2_gpu_strategies.png)

![Timelines](../results/final/charts/q2_timelines.png)

Per-task duration (s) shows what sharing costs each task:

| Task | alone (sequential) | thread ×5 | thread ×2 | process ×2 |
|---|---|---|---|---|
| infer_realtime_mobilenet (batch 1) | 2.33 | 18.49 | 12.12 | 3.93 |
| infer_batch_resnet18 | 2.13 | 9.42 | 2.28 | 3.67 |
| train_resnet18 | 9.33 | 17.11 | 9.90 | 20.77 |

| CPU strategy (smaller workload) | Makespan (s) | Urgent turnaround (s) |
|---|---|---|
| sequential, 6 PyTorch threads | 37.79 | 29.84 |
| thread ×3, 2 PyTorch threads each | **34.71** | 9.98 |
| process ×3, 2 PyTorch threads each | 35.13 | 9.72 |
| process ×6, 1 PyTorch thread each | 47.52 | 7.53 |

![CPU strategies](../results/final/charts/q2_cpu_strategies.png)

**Analysis.**

- *Scheduling theory is confirmed.* With the same work and no preemption, the makespan is the same for
  all three policies (≈21 s), but SJF gives the lowest average waiting time (5.25 s, −51 % vs FCFS), as
  the theory predicts, and Priority gives the lowest turnaround for urgent tasks (16.0 s → 3.3 s, 4.8×
  better). Choosing the policy is therefore choosing the metric to optimize.
- *Concurrency on one GPU mostly overlaps idle gaps.* Five threads cut the makespan by only 12 %, because
  the GPU is a single time-shared resource. The cost is high: every task is slower, urgent tasks finish
  4× later than under sequential Priority, and VRAM use more than doubles.
- *Priority must be enforced where contention happens.* Adding OS thread priority and stream priority
  to five threads improved urgent turnaround by only 8 % (W1). Limiting the GPU to two tasks
  (thread ×2) helped more (7.2 s), and running the two tasks in separate processes helped most (3.8 s),
  because processes do not share the GIL: the batch-1 real-time task ran in 3.9 s instead of 12.1 s.
- *Parallelism has a price.* Processes lengthened the makespan (24.7 s) because the GPU switches between
  whole contexts and each process loads its own copy of the data and models, and they need 14 s to
  start. On the CPU, 3 workers were the sweet spot; 6 workers were 26 % slower than sequential.
- *Best choice for this workload:* sequential or few-slot execution with Priority (or SJF) ordering for
  throughput and urgent latency, and a separate process only for the latency-critical task.

### 5.4 Q3 - Reducing VRAM and avoiding redundant computation

**Implementation:** `src/run_optimizations.py` (each experiment repeated 3 times; `optimizations.csv`).

| Optimization | Result | Fundamental OS concept |
|---|---|---|
| **Batch size** 64 → 32 → 16 → 8 (ResNet-18 training) | peak VRAM 1,555 → 867 → 529 → 375 MB; throughput 277 → 263 → 244 → 209 img/s. Batch 16 saves 39 % memory vs 32 for 7 % less throughput | batch size is the task's **working set**: a smaller working set lets more tasks fit (load control), at some cost in efficiency |
| **Mixed precision (AMP fp16)**, ResNet-18 | training 867 → 591 MB (−32 %), 6.19 → 3.81 s (1.6× faster); inference 472 → 319 MB, 2.03 → 1.36 s, accuracy unchanged (0.92) | smaller data representation = smaller working set and less memory traffic |
| AMP, MobileNetV3 | memory −43 %, but training **2.9× slower** (2.30 → 6.72 s) and inference 2.4× slower | an optimization must be measured per workload; depthwise convolutions do not get fast fp16 kernels here |
| AMP under concurrency (5 threads) | fp32: 2,883 MB, makespan 18.5 s, urgent 12.8 s; AMP all: **1,641 MB**, 14.4 s, **7.2 s**; AMP only for ResNet: 2,018 MB, **12.6 s**, 8.5 s | less memory per task → less contention for the shared resource |
| **`inference_mode` / `no_grad`** while collecting outputs | 2,063 MB → 224 MB (9.2× less) | keeping a reference keeps memory alive: an autograd graph attached to stored outputs is a **memory leak** |
| **Caching allocator** vs `empty_cache()` after every free | 194 µs vs 1,503 µs per 32 MB allocation (7.8×); 1 vs 200 `cudaMalloc` calls | user-level **free list** avoids a system call/driver call per allocation, like `malloc` |
| Cache kept after a task | 17 MB allocated but 1,256 MB reserved; 0 MB after `release_gpu_memory()` | cached free memory is invisible to other processes; release it between tasks (or between processes) |
| **Result cache** (2,000 Zipf-distributed requests) | hit ratio at 32 entries: FIFO 0.51, LRU 0.57, OPT 0.75. Real run with LRU-32: 12.50 s → 5.23 s (2.4×), 2,000 → 859 GPU inferences, 0 wrong answers | **page replacement**: LRU exploits temporal locality better than FIFO; OPT (Belady) is the unreachable bound |
| **Feature cache** (frozen backbone) | full fine-tune 9.06 s / 876 MB / acc 0.89; recompute features every epoch 2.90 s; compute once and cache 1.23 s / 491 MB / 0.87; 30 epochs on cached features 1.85 s / acc 0.90 | **avoid redundant computation**: compute once, reuse (like the buffer cache) |
| **Tensor dataset cache** (session 1) | 3.44 s to read + decode vs 0.073 s to load the cache (47×) | caching expensive I/O + CPU work |
| `cudnn.benchmark` autotuning (`results/cudnn_benchmark_diag.txt`) | first call for each new input shape ≈14 s vs 0.23 s without autotuning | a cache with a high fill cost only pays off if entries are reused many times |

![Batch size](../results/final/charts/q3_batch_size.png)

![Precision](../results/final/charts/q3_precision.png)

![Grad mode](../results/final/charts/q3_grad_mode.png)

![Cache policies](../results/final/charts/q3_cache_policies.png)

![Feature cache](../results/final/charts/q3_feature_cache.png)

Excerpt - releasing cached VRAM, including per-stream cuBLAS workspaces:

```python
def release_gpu_memory(device):
    torch.cuda.synchronize(device)
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear is not None:
        clear()                    # per-(thread, stream) cuBLAS workspaces are not freed by empty_cache()
    torch.cuda.empty_cache()       # return unused cached blocks to the driver
```

*Relation to OS concepts:* without this, each new worker thread left 30-150 MB behind (found while
building the experiments), like a process that never returns its freed heap to the OS.

Excerpt - LRU replacement for the result cache:

```python
class LRUCache(FIFOCache):
    def get(self, key):
        if key in self.data:
            self.data.move_to_end(key)      # mark as most recently used
        return self.data.get(key)
    # put(): evict popitem(last=False) = least recently used when full (inherited)
```

*Relation to OS concepts:* the same rule a virtual-memory system uses to choose a victim page; FIFO
evicts by insertion time, LRU by last use, OPT needs the future.

**Analysis.** Memory and time are traded against each other in two ways. Batch size trades a
little throughput for a lot of memory. Precision and caching can lower both, but only where they suit
the workload: AMP was a clear win for ResNet-18 and a clear loss for MobileNetV3. Under concurrency,
reducing each task's footprint is what makes sharing possible: with AMP the five tasks needed 43 % less
VRAM and urgent tasks finished 44 % sooner. The biggest single saving came from removing an accidental
leak (9.2×), which is the same lesson as in OS memory management: first make sure nothing holds memory
it no longer needs, then tune.

### 5.5 Q4 - Task management and failure handling

**Synchronization mechanisms used**

| Mechanism | Where | Purpose |
|---|---|---|
| `queue.Queue` (ready queue) | `scheduler.run_threads` | worker threads take the next task in policy order |
| `threading.Lock` | `run_threads`, `run_admitted_threads`, `InferenceServer` | protect shared result lists and counters (critical section) |
| Condition variable = **priority counting semaphore + VRAM budget** | `taskmanager.GpuAdmission` | admission control in front of the GPU |
| Bounded `queue.Queue(maxsize=32)` | `InferenceServer` | producer-consumer with back-pressure |
| `threading.BoundedSemaphore(1)` | `InferenceServer._run_cpu` | at most one CPU-fallback batch at a time |
| `multiprocessing` queues + poison pill | `scheduler.run_processes` | message passing between processes, clean shutdown |

Excerpt - priority-aware admission (semaphore + memory budget):

```python
@contextlib.contextmanager
def acquire(self, priority, need_mb):
    if need_mb > self.budget_mb:                       # can never fit -> refuse, never wait forever
        raise AdmissionRejected(...)
    ticket = (priority, next(self._seq))
    with self._cv:
        heapq.heappush(self._waiting, ticket)
        while not (self._waiting[0] == ticket and self._free_slots > 0 and self._free_mb >= need_mb):
            self._cv.wait()
        heapq.heappop(self._waiting)
        self._free_slots -= 1; self._free_mb -= need_mb  # slot AND memory taken in one atomic step
        self._cv.notify_all()
    try:
        yield
    finally:
        with self._cv:
            self._free_slots += 1; self._free_mb += need_mb
            self._cv.notify_all()
```

*Relation to OS concepts:* this is a monitor (lock + condition variable) implementing a counting
semaphore. Waiters are served strictly by priority (no low-priority task overtakes an urgent one at the
gate). Because both resources are acquired together, a task never holds one while waiting for the
other, so the hold-and-wait condition, and with it deadlock, is impossible. Rejecting a request that
exceeds the whole budget is the simplest form of a safety check. The VRAM estimate of each task comes
from a profiling run (its peak reserved memory alone), the same idea as estimating a working set.

![Admission](../results/final/charts/q4_admission.png)

| Variant | Makespan (s) | Urgent turnaround (s) | Peak extra VRAM (MB) | Result |
|---|---|---|---|---|
| unguarded, 5 threads | 18.69 | 12.83 | 2,924 | all ok |
| admission, 5 slots, budget 2,000 MB | 18.07 | 10.79 | **2,034** | all ok |
| admission, 2 slots (plain semaphore) | 18.70 | **7.39** | 2,066 | all ok |
| admission + oversize task (needs 4,000 MB) | 18.18 | 11.00 | 2,184 | oversize task `rejected`, others ok |

The memory budget cut peak VRAM by 30 % (−890 MB) with no loss of makespan. The measured peak
(2,034 MB) is a little above the 1,936 MB the gate admitted, because CUDA/cuBLAS overhead is not part
of the per-task estimates; a production budget should keep a margin.

**Failure handling**

Excerpt - out-of-memory recovery with a fallback path:

```python
while True:
    release_gpu_memory(device)
    r = run_task(current, device, data)
    if r["status"] != "oom":
        return r                                         # success (or a different error)
    if current.batch_size // 2 < min_batch:
        break
    current = replace(current, batch_size=current.batch_size // 2)   # halve and retry
r = run_task(cpu_spec, torch.device("cpu"), data)        # last resort: CPU fallback
r.update(attempts=" | ".join(attempts), fallback="cpu")
```

| Failure (injected) | Detection | Handling | Result |
|---|---|---|---|
| CUDA OOM, memory capped at 750 MB (`set_per_process_memory_fraction`) | `torch.cuda.OutOfMemoryError` | release cache, halve batch, retry | batch 128 → 64 → 32 OOM, **batch 16 ok** on the GPU (2.1 s) |
| CUDA OOM, cap 150 MB | same | down to batch 4, then CPU | 6 GPU attempts OOM → **CPU ok** (7.2 s), `fallback=cpu` |
| Corrupt JPEG bytes (9 requests) | decode raises | reject, `error_flag=True` | 9/9 flagged `corrupt_input` |
| NaN pixels (5) / wrong shape (5) | `validate_batch()` on the host | reject before reaching the GPU | 10/10 flagged `invalid_input` |
| Values that overflow float16 (5) | non-finite logits after AMP | recompute those rows in fp32 | 5/5 recovered (`fp32_fallback`) |
| Simulated GPU error (3) | exception in the GPU path | run the group on the CPU lane (BoundedSemaphore) | 3/3 answered (`cpu_fallback`) |
| Corrupt training batch | `validate_batch()` | skip the batch, record the reason | `ok_with_skips`: "step 2: bad shape (32, 3, 100, 224)" |
| NaN loss | `torch.isfinite(loss)` check | stop the task, no result reported | `invalid_data`: "non-finite loss at step 2" |
| Worker process crash (`os._exit(3)`) | worker no longer alive while its task is in flight | mark task `worker_crashed`, supervisor spawns a new worker | other 5 tasks completed, `worker_restarts=1` |

*Why validate labels on the host:* an out-of-range label on the GPU triggers a device-side assert that
corrupts the whole CUDA context, which would take down every thread in the process (W5). Checking a
small tensor on the CPU is cheap insurance.

**Producer-consumer inference server** (`InferenceServer`, 400 requests, Poisson arrivals, 2 consumer
threads, bounded queue of 32):

| | no batching (max 1) | dynamic batching (max 16, wait ≤ 2 ms) |
|---|---|---|
| answered / lost | 400 / 0 | 400 / 0 |
| throughput | 157.6 req/s | **227.1 req/s** (+44 %) |
| latency p50 / p95 | 177.1 / 333.9 ms | **19.7 / 116.3 ms** |
| GPU batches | 400 | 123 |
| producer blocked by full queue | 0.63 s | 0.01 s |
| accuracy on clean requests | 0.91 | 0.91 |

![Server](../results/final/charts/q4_server.png)

Dynamic batching lets each consumer drain several waiting requests per GPU call, so the bounded queue
rarely fills (back-pressure fell from 0.63 s to 0.01 s) and the median latency fell 9×. One side effect
appeared in the logs: with batching, 6 healthy requests that shared a batch with a simulated GPU error
were also sent to the slower CPU lane. A finer fallback (retrying only the failing request) would avoid
this.

## 6. Conclusion

The classic OS designs for concurrency are still the foundation of a modern AI stack, but each appears
in a new place. Scheduling policies behaved exactly as the textbook predicts (SJF −51 % average waiting
time, Priority 4.8× faster urgent turnaround), yet OS priorities alone did not reach the GPU: the GIL
and the GPU's own time-slicing caused priority inversion. Concurrency on a single GPU gained only 12 % in
makespan while doubling memory use and slowing every task, so control is needed at the point where
the shared resource is acquired. A priority-aware semaphore with a VRAM budget (working-set admission,
designed to avoid deadlock) reduced peak VRAM by 30 % without losing throughput. Memory optimizations
are the working-set and caching ideas of virtual memory applied to VRAM: AMP, `inference_mode`, an LRU
result cache and a feature cache saved up to 9× memory or 2.4-7× time, but only when they suited the
model (AMP slowed MobileNetV3 2.9×), so every optimization must be measured. Finally, robust concurrent
systems need fault isolation: validation before the GPU, OOM back-off with a CPU fallback, output
checks, and a supervisor that restarts crashed workers kept every task and every request accounted for.

## 7. References

[1] A. Silberschatz, P. B. Galvin and G. Gagne, *Operating System Concepts*, 10th ed. Hoboken, NJ: Wiley, 2018.

[2] A. S. Tanenbaum and H. Bos, *Modern Operating Systems*, 4th ed. Boston, MA: Pearson, 2015.

[3] W. Stallings, *Operating Systems: Internals and Design Principles*, 9th ed. Pearson, 2018.

[4] E. W. Dijkstra, "Cooperating sequential processes," Technological University Eindhoven, Tech. Rep. EWD-123, 1965.

[5] C. A. R. Hoare, "Monitors: An operating system structuring concept," *Communications of the ACM*, vol. 17, no. 10, pp. 549-557, 1974.

[6] E. G. Coffman, M. Elphick and A. Shoshani, "System deadlocks," *ACM Computing Surveys*, vol. 3, no. 2, pp. 67-78, 1971.

[7] L. Sha, R. Rajkumar and J. P. Lehoczky, "Priority inheritance protocols: An approach to real-time synchronization," *IEEE Transactions on Computers*, vol. 39, no. 9, pp. 1175-1185, 1990.

[8] P. J. Denning, "The working set model for program behavior," *Communications of the ACM*, vol. 11, no. 5, pp. 323-333, 1968.

[9] L. A. Belady, "A study of replacement algorithms for a virtual-storage computer," *IBM Systems Journal*, vol. 5, no. 2, pp. 78-101, 1966.

[10] NVIDIA, "CUDA C++ Programming Guide." https://docs.nvidia.com/cuda/cuda-c-programming-guide/

[11] PyTorch, "CUDA semantics." https://pytorch.org/docs/stable/notes/cuda.html

[12] Microsoft, "Scheduling Priorities," Win32 documentation. https://learn.microsoft.com/en-us/windows/win32/procthread/scheduling-priorities

[13] Microsoft DirectX Developer Blog, "Hardware Accelerated GPU Scheduling," 2020. https://devblogs.microsoft.com/directx/hardware-accelerated-gpu-scheduling/

[14] The Linux Kernel documentation, "EEVDF Scheduler." https://docs.kernel.org/scheduler/sched-eevdf.html

[15] P. Micikevicius et al., "Mixed precision training," in *Proc. ICLR*, 2018 (arXiv:1710.03740).

[16] S. Gross, "PEP 703 - Making the Global Interpreter Lock Optional in CPython," 2023. https://peps.python.org/pep-0703/

[17] NVIDIA, "Multi-Process Service." https://docs.nvidia.com/deploy/mps/index.html

[18] NVIDIA, "Multi-Instance GPU User Guide." https://docs.nvidia.com/datacenter/tesla/mig-user-guide/

[19] W. Kwon et al., "Efficient memory management for large language model serving with PagedAttention," in *Proc. ACM SOSP*, 2023.

[20] D. Crankshaw et al., "Clipper: A low-latency online prediction serving system," in *Proc. USENIX NSDI*, 2017.

[21] K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE CVPR*, 2016.

[22] A. Howard et al., "Searching for MobileNetV3," in *Proc. IEEE/CVF ICCV*, 2019.

[23] A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in *Proc. NeurIPS*, 2019.

[24] fahmindra, "padang-cuisine" dataset, Hugging Face. https://huggingface.co/datasets/fahmindra/padang-cuisine

[25] Python Software Foundation, "multiprocessing - Process-based parallelism." https://docs.python.org/3/library/multiprocessing.html

## 8. Appendix: how to reproduce

```powershell
cd "D:\AoL OS"
$py = ".\.venv\Scripts\python.exe"
& $py src\prepare_data.py          # tensor cache + I/O benchmark
& $py src\train_reference.py       # reference models for inference tasks
powershell -ExecutionPolicy Bypass -File .\run_final.ps1   # all measurements (~28 min) + charts
& $py src\draw_diagram.py          # block diagram
& $py src\show_results.py final    # summary table
```

Quick smoke tests (seconds to a few minutes): add `--quick --out quick` to `run_strategies.py`
(`--suite q2-gpu`), `run_optimizations.py` and `run_taskmanager.py`.

| File | Role |
|---|---|
| `src/common.py` | paths, data loading, models, NVML VRAM sampler, memory release, warm-up |
| `src/tasks.py` | task definition, training/inference loop, input validation, fault injection |
| `src/scheduler.py` | FCFS/Priority/SJF, sequential/thread/process executors, supervisor |
| `src/osprio.py` | priority → Windows process/thread priority and CUDA stream priority |
| `src/taskmanager.py` | admission semaphore, OOM recovery, producer-consumer inference server |
| `src/run_strategies.py`, `run_optimizations.py`, `run_taskmanager.py` | Q2 / Q3 / Q4 experiments |
| `src/make_charts.py`, `src/draw_diagram.py` | charts, tables, block diagram |
| `results/final/` | raw CSV results, logs, charts, `report_tables.md` |
