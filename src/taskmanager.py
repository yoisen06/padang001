"""Q4: synchronization between AI tasks and failure handling.

GpuAdmission        priority-aware counting semaphore + VRAM budget (admission control)
run_with_oom_recovery  OOM -> release memory -> halve batch -> retry -> CPU fallback
InferenceServer     bounded producer/consumer queue, dynamic batching, input/output validation,
                    fp16 -> fp32 fallback, CPU fallback lane guarded by a BoundedSemaphore
"""
import contextlib
import heapq
import io
import itertools
import queue
import random
import threading
import time
from dataclasses import replace

import numpy as np
import torch
from PIL import Image, ImageOps

from common import IMG_SIZE, MEAN, RAW_DIR, STD, build_model, reference_path, release_gpu_memory, to_input
from osprio import make_stream
from tasks import TaskSpec, run_task, validate_batch


# ---------------------------------------------------------------- admission control

class AdmissionRejected(RuntimeError):
    pass


class GpuAdmission:
    """A task may enter the GPU only when (a) a slot is free and (b) its estimated VRAM fits the
    remaining budget. Both are taken in ONE atomic step under one condition variable, so a task
    never holds one resource while waiting for the other (no hold-and-wait -> no deadlock).
    Waiters are served strictly in priority order (heap), so a low-priority task cannot overtake
    an urgent one; a task that can never fit is rejected instead of waiting forever."""

    def __init__(self, slots: int, budget_mb: float):
        self.slots, self.budget_mb = slots, budget_mb
        self._free_slots, self._free_mb = slots, budget_mb
        self._cv = threading.Condition()
        self._waiting: list[tuple[int, int]] = []
        self._seq = itertools.count()
        self.max_in_use_mb = 0.0

    @contextlib.contextmanager
    def acquire(self, priority: int, need_mb: float):
        if need_mb > self.budget_mb:
            raise AdmissionRejected(f"needs {need_mb:.0f} MB > budget {self.budget_mb:.0f} MB")
        ticket = (priority, next(self._seq))
        t0 = time.perf_counter()
        with self._cv:
            heapq.heappush(self._waiting, ticket)
            while not (self._waiting[0] == ticket and self._free_slots > 0 and self._free_mb >= need_mb):
                self._cv.wait()
            heapq.heappop(self._waiting)
            self._free_slots -= 1
            self._free_mb -= need_mb
            self.max_in_use_mb = max(self.max_in_use_mb, self.budget_mb - self._free_mb)
            self._cv.notify_all()  # the next waiter in line may fit as well
        try:
            yield time.perf_counter() - t0
        finally:
            with self._cv:
                self._free_slots += 1
                self._free_mb += need_mb
                self._cv.notify_all()


def run_admitted_threads(tasks, device, data, admission: GpuAdmission, need_mb: dict, logger):
    """N worker threads; each task must pass the admission gate before touching the GPU."""
    ready = queue.Queue()
    for spec in sorted(tasks, key=lambda t: t.priority):
        ready.put(spec)
    results, lock = [], threading.Lock()

    def worker(wid):
        while True:
            try:
                spec = ready.get_nowait()
            except queue.Empty:
                return
            submitted = time.time()
            try:
                with admission.acquire(spec.priority, need_mb[spec.name]) as waited:
                    logger.info(f"admit {spec.name} after {waited:.2f}s (need {need_mb[spec.name]:.0f} MB)")
                    stream = make_stream(spec.priority, device)
                    with torch.cuda.stream(stream):
                        r = run_task(spec, device, data, bar_position=wid, per_task_memory=False)
                    r["admission_wait_s"] = round(waited, 3)
            except AdmissionRejected as exc:
                now = time.time()
                r = {**spec.__dict__, "status": "rejected", "error": str(exc), "start_wall": now,
                     "end_wall": now, "duration_s": 0.0, "admission_wait_s": 0.0}
            r.update(worker=wid, need_mb=need_mb[spec.name], submitted_wall=submitted)
            with lock:
                results.append(r)

    threads = [threading.Thread(target=worker, args=(i,), name=f"worker-{i}") for i in range(len(tasks))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


# ---------------------------------------------------------------- OOM recovery

def run_with_oom_recovery(spec: TaskSpec, device, data, logger, min_batch=4, cpu_subset=None) -> dict:
    """Retry with a halved batch after an out-of-memory error; fall back to the CPU at the end."""
    attempts = []
    current = spec
    while True:
        release_gpu_memory(device)
        r = run_task(current, device, data)
        attempts.append(f"gpu bs={current.batch_size}: {r['status']}")
        logger.info(f"  attempt {attempts[-1]}")
        if r["status"] != "oom":
            r.update(attempts=" | ".join(attempts), fallback="none" if len(attempts) == 1 else "smaller_batch")
            return r
        if current.batch_size // 2 < min_batch:
            break
        current = replace(current, batch_size=current.batch_size // 2)
    release_gpu_memory(device)
    cpu_spec = replace(current, subset=cpu_subset or current.subset)
    r = run_task(cpu_spec, torch.device("cpu"), data)
    attempts.append(f"cpu bs={cpu_spec.batch_size}: {r['status']}")
    logger.info(f"  attempt {attempts[-1]}")
    r.update(attempts=" | ".join(attempts), fallback="cpu")
    return r


# ---------------------------------------------------------------- inference server

FAULTS = {"corrupt_bytes": 0.03, "nan_pixels": 0.02, "wrong_shape": 0.02, "extreme_values": 0.02,
          "valid_jpeg": 0.05, "gpu_error": 0.01}


def make_requests(test_images, files, n, seed=11):
    """Mostly cached uint8 tensors, plus raw JPEG bytes and injected faults."""
    rng = random.Random(seed)
    requests = []
    for i in range(n):
        idx = rng.randrange(len(test_images))
        kind, roll, acc = "tensor", rng.random(), 0.0
        for fault, p in FAULTS.items():
            acc += p
            if roll < acc:
                kind = fault
                break
        x = test_images[idx]
        if kind == "valid_jpeg":
            x = (RAW_DIR / files[idx]).read_bytes()
        elif kind == "corrupt_bytes":
            raw = bytearray((RAW_DIR / files[idx]).read_bytes()[:2000])
            raw[20:200] = bytes(rng.randrange(256) for _ in range(180))
            x = bytes(raw)
        elif kind == "nan_pixels":
            x = x.float()
            x[0, :8, :8] = float("nan")
        elif kind == "wrong_shape":
            x = x[:, :100, :]
        elif kind == "extreme_values":
            x = x.float() * 1e5  # finite, but overflows float16 (max 65504) inside the network
        requests.append({"id": i, "kind": kind, "image": idx, "x": x})
    return requests


def decode_request(x):
    """bytes -> uint8 CHW tensor; tensors pass through. Raises on undecodable data."""
    if isinstance(x, (bytes, bytearray)):
        with Image.open(io.BytesIO(x)) as img:
            img = ImageOps.fit(img.convert("RGB"), (IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)
    return x


class InferenceServer:
    def __init__(self, device, max_batch=16, queue_size=32, consumers=2, max_wait_ms=2.0, amp=True):
        self.device, self.max_batch, self.consumers = device, max_batch, consumers
        self.max_wait, self.amp = max_wait_ms / 1000, amp
        self.requests = queue.Queue(maxsize=queue_size)  # bounded buffer -> back-pressure on the producer
        self.results, self.lock = [], threading.Lock()   # lock guards results and counters
        self.cpu_lane = threading.BoundedSemaphore(1)    # at most one CPU fallback at a time
        self.producer_blocked_s = 0.0
        self.batches = 0
        self.model = self._load(device)
        self.cpu_model = None

    @staticmethod
    def _load(device):
        model = build_model("resnet18").to(device).eval()
        model.load_state_dict(torch.load(reference_path("resnet18"), map_location=device))
        return model

    # producer -----------------------------------------------------------
    def produce(self, requests, mean_gap_ms=4.0, seed=3):
        rng = random.Random(seed)
        for req in requests:
            time.sleep(rng.expovariate(1000 / mean_gap_ms))  # Poisson arrivals
            req["arrival"] = time.perf_counter()
            t0 = time.perf_counter()
            self.requests.put(req)  # blocks while the buffer is full
            self.producer_blocked_s += time.perf_counter() - t0
        for _ in range(self.consumers):
            self.requests.put(None)  # one stop signal per consumer

    # consumer -----------------------------------------------------------
    def _next_batch(self):
        first = self.requests.get()
        if first is None:
            return None
        batch, deadline = [first], time.perf_counter() + self.max_wait
        while len(batch) < self.max_batch:
            try:
                item = self.requests.get(timeout=max(0.0, deadline - time.perf_counter()))
            except queue.Empty:
                break
            if item is None:
                self.requests.put(None)  # leave the stop signal for this consumer's next loop
                break
            batch.append(item)
        return batch

    def _finish(self, req, status, pred=None, path="gpu"):
        done = time.perf_counter()
        with self.lock:
            self.results.append({"id": req["id"], "kind": req["kind"], "status": status, "path": path,
                                 "prediction": pred, "error_flag": status != "ok",
                                 "latency_ms": round((done - req["arrival"]) * 1000, 3)})

    @staticmethod
    def _forward(model, x, device, amp):
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16,
                                                    enabled=amp and device.type == "cuda"):
            if x.dtype == torch.uint8:
                inp = to_input(x, device)
            else:  # float requests (already validated as finite)
                inp = (x.to(device).div(255) - MEAN.to(device)) / STD.to(device)
            return model(inp).float()

    def _run_cpu(self, items):
        with self.cpu_lane:  # BoundedSemaphore: only one request batch may use the CPU lane
            if self.cpu_model is None:
                self.cpu_model = self._load(torch.device("cpu"))
            logits = self._forward(self.cpu_model, torch.stack([x for _, x in items]),
                                   torch.device("cpu"), amp=False)
        for (req, _), row in zip(items, logits):
            ok = torch.isfinite(row).all().item()
            self._finish(req, "ok" if ok else "invalid_output", int(row.argmax()) if ok else None, "cpu_fallback")

    def consume(self, wid):
        stream = make_stream(0, self.device)
        with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
            while (batch := self._next_batch()) is not None:
                with self.lock:
                    self.batches += 1
                valid = []
                for req in batch:  # input validation: decode + structural checks
                    try:
                        x = decode_request(req["x"])
                    except Exception:
                        self._finish(req, "corrupt_input", path="rejected")
                        continue
                    reason = validate_batch(x.unsqueeze(0))
                    if reason:
                        self._finish(req, "invalid_input", path="rejected")
                        continue
                    valid.append((req, x))
                if not valid:
                    continue
                # Tensors with different dtypes (uint8 vs float) are run as separate groups
                for dtype in {x.dtype for _, x in valid}:
                    group = [(r, x) for r, x in valid if x.dtype == dtype]
                    try:
                        if any(r["kind"] == "gpu_error" for r, _ in group):
                            raise RuntimeError("simulated GPU failure")
                        logits = self._forward(self.model, torch.stack([x for _, x in group]),
                                               self.device, self.amp)
                    except (torch.cuda.OutOfMemoryError, RuntimeError):
                        self._run_cpu(group)  # fallback path for the whole group
                        continue
                    finite = torch.isfinite(logits).all(1).cpu()
                    retry = [item for item, ok in zip(group, finite) if not ok]
                    for (req, _), row, ok in zip(group, logits.argmax(1).cpu(), finite):
                        if ok:
                            self._finish(req, "ok", int(row))
                    if retry:  # output validation failed (fp16 overflow) -> recompute in fp32
                        logits32 = self._forward(self.model, torch.stack([x for _, x in retry]),
                                                 self.device, amp=False)
                        for (req, _), row in zip(retry, logits32):
                            ok = torch.isfinite(row).all().item()
                            self._finish(req, "ok" if ok else "invalid_output",
                                         int(row.argmax()) if ok else None, "fp32_fallback")

    def serve(self, requests):
        t0 = time.perf_counter()
        workers = [threading.Thread(target=self.consume, args=(i,), name=f"consumer-{i}")
                   for i in range(self.consumers)]
        for w in workers:
            w.start()
        producer = threading.Thread(target=self.produce, args=(requests,), name="producer")
        producer.start()
        producer.join()
        for w in workers:
            w.join()
        return time.perf_counter() - t0
