"""Task dispatcher with three executors and three scheduling policies.

Executors
  sequential : one thread runs the tasks one after another (baseline)
  thread     : N worker threads in ONE process share one CUDA context (concurrency)
  process    : N worker processes, each with its own CUDA context / CPU threads (parallelism)

Policies (non-preemptive, all tasks arrive at t = 0)
  fcfs     : submission order
  priority : lowest priority number first; ALSO raises OS thread/process priority and CUDA
             stream priority of urgent tasks while they run
  sjf      : shortest predicted burst first; burst predicted with exponential averaging
             tau(n+1) = alpha * t(n) + (1 - alpha) * tau(n), as in the textbook CPU scheduler
"""
import contextlib
import json
import multiprocessing as mp
import os
import queue
import threading
import time
from dataclasses import asdict
from pathlib import Path

import psutil
import torch

from common import VramSampler, get_device, load_cached, mb, release_gpu_memory, warmup
from metrics import add_schedule_metrics, summarize
from osprio import make_stream, set_process_priority, set_thread_priority
from tasks import TaskSpec, run_task

POLICIES = ("fcfs", "priority", "sjf")
EXECUTORS = ("sequential", "thread", "process")
PHYSICAL_CORES = psutil.cpu_count(logical=False) or 1


# ---------------------------------------------------------------- burst prediction (SJF)

class BurstPredictor:
    def __init__(self, path: Path, alpha: float = 0.5):
        self.path, self.alpha = path, alpha
        self.table = json.loads(path.read_text()) if path.exists() else {}

    @staticmethod
    def _initial_guess(spec: TaskSpec) -> float:
        """Rough cost model used before any measurement exists."""
        images = (spec.subset or (813 if spec.kind == "train" else 180)) * spec.epochs
        cost = images * (3.0 if spec.kind == "train" else 1.0)
        cost *= 1.0 if spec.arch == "resnet18" else 0.5
        cost *= 4.0 if spec.batch_size == 1 else 1.0
        return cost / 250.0

    def predict(self, spec: TaskSpec, profile: str) -> float:
        return self.table.get(f"{profile}|{spec.name}", self._initial_guess(spec))

    def update(self, results: list[dict], profile: str) -> None:
        for r in results:
            if r["status"] != "ok":
                continue
            key = f"{profile}|{r['name']}"
            old = self.table.get(key)
            self.table[key] = round(r["duration_s"] if old is None
                                    else self.alpha * r["duration_s"] + (1 - self.alpha) * old, 4)
        self.path.write_text(json.dumps(self.table, indent=2))


def order_tasks(tasks: list[TaskSpec], policy: str, predictor: BurstPredictor, profile: str):
    if policy == "fcfs":
        return list(tasks)
    if policy == "priority":
        return sorted(tasks, key=lambda t: t.priority)  # stable: FCFS among equal priority
    if policy == "sjf":
        return sorted(tasks, key=lambda t: predictor.predict(t, profile))
    raise ValueError(policy)


# ---------------------------------------------------------------- executors

def _load_data(device: torch.device) -> dict:
    pin = device.type == "cuda"
    return {"train": load_cached("train", pin), "test": load_cached("test", pin)}


def _cpu_threads(slots: int) -> int:
    return max(1, PHYSICAL_CORES // slots)


def run_sequential(ordered, device, data, use_os_priority, logger):
    results = []
    for spec in ordered:
        prio = set_thread_priority(spec.priority) if use_os_priority else "default"
        logger.info(f"start {spec.name}")
        r = run_task(spec, device, data)
        r.update(worker=0, os_priority=prio)
        logger.info(f"done  {spec.name} {r['status']} {r['duration_s']}s")
        results.append(r)
    if use_os_priority:
        set_thread_priority(1)
    return results


def run_threads(ordered, device, data, slots, use_os_priority, logger):
    ready = queue.Queue()  # FIFO filled in policy order = the ready queue of the dispatcher
    for spec in ordered:
        ready.put(spec)
    results, lock = [], threading.Lock()

    def worker(wid: int):
        while True:
            try:
                spec = ready.get_nowait()
            except queue.Empty:
                return
            prio = set_thread_priority(spec.priority) if use_os_priority else "default"
            stream = make_stream(spec.priority if use_os_priority else 1, device)
            ctx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
            logger.info(f"start {spec.name}")
            with ctx:
                r = run_task(spec, device, data, bar_position=wid, per_task_memory=False)
            r.update(worker=wid, os_priority=prio,
                     stream_priority=stream.priority if stream is not None else None)
            logger.info(f"done  {spec.name} {r['status']} {r['duration_s']}s")
            with lock:  # results list is shared by all worker threads
                results.append(r)

    threads = [threading.Thread(target=worker, args=(i,), name=f"worker-{i}") for i in range(slots)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def _process_worker(wid: int, device_name: str, torch_threads: int, use_os_priority: bool,
                    inbox, outbox):
    """Runs in a separate (spawned) process: own interpreter, own CUDA context, own allocator."""
    t0 = time.time()
    torch.set_num_threads(torch_threads)
    device = get_device(device_name)
    data = _load_data(device)
    warmup(device)
    outbox.put(("ready", wid, {"pid": os.getpid(), "init_s": round(time.time() - t0, 3)}))
    while True:
        spec = inbox.get()
        if spec is None:
            break
        prio = set_process_priority(spec.priority) if use_os_priority else "default"
        r = run_task(spec, device, data, bar_position=wid)
        r.update(worker=wid, pid=os.getpid(), os_priority=prio)
        outbox.put(("result", wid, r))
    if device.type == "cuda":
        outbox.put(("bye", wid, {"ctx_peak_reserved_mb": mb(torch.cuda.max_memory_reserved(device))}))
    else:
        outbox.put(("bye", wid, {}))


def run_processes(ordered, device_name, slots, use_os_priority, logger, sampler_factory, respawn=False):
    """respawn=True acts as a supervisor: a crashed worker is replaced by a fresh process."""
    ctx = mp.get_context("spawn")
    outbox = ctx.Queue()
    inboxes = [ctx.Queue() for _ in range(slots)]
    torch_threads = _cpu_threads(slots)

    def new_worker(i):
        return ctx.Process(target=_process_worker, name=f"worker-{i}",
                           args=(i, device_name, torch_threads, use_os_priority, inboxes[i], outbox))

    procs = [new_worker(i) for i in range(slots)]
    starting: set[int] = set()
    restarts = 0
    pending = list(ordered)
    in_flight: dict[int, TaskSpec] = {}
    results = []
    # The sampler starts before spawning so the per-process CUDA contexts are part of the footprint.
    with sampler_factory() as sampler:
        spawn_start = time.time()
        for p in procs:
            p.start()
        ready_info = {}
        while len(ready_info) < slots:
            kind, wid, info = _get(outbox, procs)
            ready_info[wid] = info
        startup_s = time.time() - spawn_start
        idle_workers_mb = sampler.current_mb()
        logger.info(f"{slots} worker processes ready in {startup_s:.2f}s "
                    f"(pids {[i['pid'] for i in ready_info.values()]}), GPU used {idle_workers_mb} MB")
        batch_start = time.time()

        def dispatch(wid):
            if pending:
                in_flight[wid] = pending.pop(0)
                inboxes[wid].put(in_flight[wid])
                logger.info(f"dispatch {in_flight[wid].name} -> worker-{wid}")

        for wid in range(slots):
            dispatch(wid)
        while in_flight or (pending and starting):
            kind, wid, payload = _get(outbox, procs, in_flight)
            if kind == "ready":  # a respawned worker finished starting up
                starting.discard(wid)
                logger.info(f"worker-{wid} restarted (pid {payload['pid']})")
                dispatch(wid)
                continue
            results.append(payload)
            logger.info(f"{'CRASH' if kind == 'crashed' else 'done '} {payload['name']} "
                        f"{payload['status']} {payload['duration_s']}s")
            in_flight.pop(wid, None)
            if kind == "crashed" and respawn and pending:
                procs[wid].join(timeout=5)
                inboxes[wid] = ctx.Queue()
                procs[wid] = new_worker(wid)
                procs[wid].start()
                starting.add(wid)
                restarts += 1
                continue
            if procs[wid].is_alive():
                dispatch(wid)
            if not in_flight and not starting and pending:  # every worker died: report the rest
                now = time.time()
                results += [{**asdict(s), "status": "not_run", "error": "no live worker", "worker": None,
                             "start_wall": now, "end_wall": now, "duration_s": 0.0} for s in pending]
                pending.clear()
        batch_end = time.time()

    ctx_info = {}
    alive = [wid for wid, p in enumerate(procs) if p.is_alive()]
    for wid in alive:
        inboxes[wid].put(None)  # poison pill: tells the worker to exit
    with contextlib.suppress(queue.Empty):
        while len(ctx_info) < len(alive):  # drain before join so no worker blocks on a full pipe
            kind, wid, info = outbox.get(timeout=10)
            if kind == "bye":
                ctx_info[wid] = info
    for p in procs:
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()
    extra = {"startup_s": round(startup_s, 3), "torch_threads_per_worker": torch_threads,
             "worker_init_s_avg": round(sum(i["init_s"] for i in ready_info.values()) / slots, 3),
             "worker_restarts": restarts}
    if idle_workers_mb is not None:
        extra["workers_idle_delta_mb"] = round(idle_workers_mb - sampler.baseline_mb, 1)
        extra["context_mb_per_worker"] = round(extra["workers_idle_delta_mb"] / slots, 1)
    reserved = [i.get("ctx_peak_reserved_mb") for i in ctx_info.values() if i.get("ctx_peak_reserved_mb")]
    if reserved:
        extra["sum_worker_peak_reserved_mb"] = round(sum(reserved), 1)
    return results, batch_start, batch_end, sampler, extra


def _get(outbox, procs, in_flight=None):
    """Blocking receive that notices a dead worker instead of hanging forever."""
    while True:
        try:
            return outbox.get(timeout=1.0)
        except queue.Empty:
            for wid, p in enumerate(procs):
                if not p.is_alive() and (in_flight is None or wid in in_flight):
                    if in_flight is None:
                        raise RuntimeError(f"worker-{wid} died during start-up (exit code {p.exitcode})")
                    spec = in_flight[wid]
                    now = time.time()
                    return ("crashed", wid, {**asdict(spec), "status": "worker_crashed",
                                             "error": f"exit code {p.exitcode}", "worker": wid,
                                             "start_wall": now, "end_wall": now, "duration_s": 0.0})


# ---------------------------------------------------------------- one batch

def run_batch(tasks, executor, policy, slots, device_name, predictor, profile, logger, data=None,
              respawn=False):
    device = get_device(device_name)
    use_os_priority = policy == "priority"
    ordered = order_tasks(tasks, policy, predictor, profile)
    if policy == "sjf":
        logger.info("SJF predicted bursts: " +
                    ", ".join(f"{t.name}={predictor.predict(t, profile):.2f}s" for t in ordered))
    logger.info(f"executor={executor} policy={policy} slots={slots} device={device} "
                f"order={[t.name for t in ordered]}")
    extra = {"executor": executor, "policy": policy, "slots": slots, "device_kind": device.type}

    if executor == "process":
        if torch.cuda.is_initialized():  # memory left by earlier in-process runs of a suite
            release_gpu_memory(device)
        results, batch_start, batch_end, sampler, more = run_processes(
            ordered, device_name, slots, use_os_priority, logger, VramSampler, respawn)
        extra.update(more)
    else:
        if data is None:
            data = _load_data(device)
        if device.type == "cpu":
            torch.set_num_threads(PHYSICAL_CORES if executor == "sequential" else _cpu_threads(slots))
        extra["torch_threads_per_worker"] = torch.get_num_threads()
        release_gpu_memory(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with VramSampler() as sampler:
            batch_start = time.time()
            if executor == "sequential":
                results = run_sequential(ordered, device, data, use_os_priority, logger)
            else:
                results = run_threads(ordered, device, data, slots, use_os_priority, logger)
            batch_end = time.time()
        if device.type == "cuda":
            extra["process_peak_alloc_mb"] = mb(torch.cuda.max_memory_allocated(device))
            extra["process_peak_reserved_mb"] = mb(torch.cuda.max_memory_reserved(device))
        release_gpu_memory(device)

    add_schedule_metrics(results, batch_start)
    label = f"{executor}-{policy}-{slots}"
    summary = summarize(label, results, batch_start, batch_end, sampler, extra)
    for r in results:
        r.update(strategy=label, executor=executor, policy=policy, slots=slots)
    if executor == "sequential":
        predictor.update(results, profile)
    results.sort(key=lambda r: r["start_wall"])
    return results, summary
