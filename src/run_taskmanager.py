"""Q4: task management (synchronization) and failure handling experiments.

  admission   5 concurrent threads: unguarded vs GpuAdmission (priority semaphore + VRAM budget),
              plus a task larger than the budget that must be rejected, not deadlock
  oom         memory cap via set_per_process_memory_fraction -> OOM -> halve batch -> CPU fallback
  server      producer/consumer inference server with injected faults; batch 1 vs dynamic batching
  faults      process pool with a crashing worker (supervisor respawns it), corrupt batch, NaN loss

Usage:
  python src/run_taskmanager.py --quick --out quick
  python src/run_taskmanager.py --out final
"""
import argparse
import statistics
import time
from dataclasses import asdict

import torch

from common import (VramSampler, append_csv, get_device, get_logger, load_cached, mb, out_dir,
                    release_gpu_memory, set_seed, system_info, warmup)
from metrics import add_schedule_metrics, summarize
from scheduler import BurstPredictor, run_batch
from taskmanager import GpuAdmission, InferenceServer, make_requests, run_admitted_threads, run_with_oom_recovery
from tasks import TaskSpec, default_tasks, run_task

EXPERIMENTS = ["admission", "oom", "server", "faults"]


def exp_admission(device, data, quick, out, logger, budget_mb):
    tasks = default_tasks(quick)
    # Calibration ("profiling") pass: each task alone -> its reserved VRAM is the admission estimate
    need_mb = {}
    for spec in tasks:
        r = run_task(spec, device, data)
        need_mb[spec.name] = r["peak_reserved_mb"]
    logger.info(f"VRAM estimates (MB): {need_mb}")

    rows, task_rows = [], []
    predictor = BurstPredictor(out / "bursts.json")
    variants = [("unguarded thread x5", None),
                (f"admission slots=5 budget={budget_mb:.0f}MB", GpuAdmission(5, budget_mb)),
                ("admission slots=2 (plain semaphore)", GpuAdmission(2, 1e9)),
                (f"admission + oversize task", GpuAdmission(5, budget_mb))]
    for name, admission in variants:
        set_seed(42)
        if admission is None:
            results, summary = run_batch(tasks, "thread", "priority", len(tasks), "cuda", predictor,
                                         "cuda-q4", logger, data=data)
        else:
            run_tasks, needs = list(tasks), dict(need_mb)
            if "oversize" in name:
                big = TaskSpec("train_resnet18_bs256", "train", "resnet18", batch_size=256, priority=2)
                run_tasks.append(big)
                needs[big.name] = budget_mb * 2
            release_gpu_memory(device)
            torch.cuda.reset_peak_memory_stats(device)
            with VramSampler() as sampler:
                start = time.time()
                results = run_admitted_threads(run_tasks, device, data, admission, needs, logger)
                end = time.time()
            add_schedule_metrics(results, start)
            summary = summarize(name, results, start, end, sampler,
                                {"process_peak_reserved_mb": mb(torch.cuda.max_memory_reserved(device)),
                                 "admission_max_in_use_mb": round(admission.max_in_use_mb, 1)})
            release_gpu_memory(device)
        for r in results:
            r["variant"] = name
        task_rows += results
        rows.append({"experiment": "admission", "variant": name, "makespan_s": summary["makespan_s"],
                     "high_prio_avg_turnaround_s": summary["high_prio_avg_turnaround_s"],
                     "avg_turnaround_s": summary["avg_turnaround_s"],
                     "gpu_delta_peak_mb": summary.get("gpu_delta_peak_mb"),
                     "process_peak_reserved_mb": summary.get("process_peak_reserved_mb"),
                     "admission_max_in_use_mb": summary.get("admission_max_in_use_mb"),
                     "failed_or_rejected": summary["failed"],
                     "statuses": ", ".join(f"{r['name']}={r['status']}" for r in results
                                           if r["status"] != "ok")})
    return rows, task_rows


def exp_oom(device, data, quick, logger):
    total_mb = torch.cuda.get_device_properties(device).total_memory / 2**20
    rows = []
    cases = [("cap 750 MB: smaller batch succeeds", 750, None),
             ("cap 150 MB: GPU impossible -> CPU", 150, 64)]
    for name, cap, cpu_subset in cases:
        spec = TaskSpec("train_resnet18_bs128", "train", "resnet18", batch_size=128, epochs=1,
                        subset=128 if quick else 256)
        release_gpu_memory(device)
        torch.cuda.set_per_process_memory_fraction(cap / total_mb, device.index or 0)
        logger.info(f"OOM case: {name}")
        t0 = time.perf_counter()
        try:
            r = run_with_oom_recovery(spec, device, data, logger, min_batch=4, cpu_subset=cpu_subset)
        finally:
            torch.cuda.set_per_process_memory_fraction(1.0, device.index or 0)
            release_gpu_memory(device)
        rows.append({"experiment": "oom_recovery", "variant": name, "cap_mb": cap,
                     "final_status": r["status"], "final_device": r["device"],
                     "final_batch": r["batch_size"], "fallback": r["fallback"], "attempts": r["attempts"],
                     "total_s": round(time.perf_counter() - t0, 3), "accuracy": r.get("accuracy")})
    return rows


def exp_server(device, data, quick, logger):
    images, labels = data["test"]
    files = torch.load(__import__("common").CACHE_DIR / "test.pt")["files"]
    n = 120 if quick else 400
    rows, request_rows = [], []
    for max_batch in (1, 16):
        requests = make_requests(images, files, n)
        server = InferenceServer(device, max_batch=max_batch, queue_size=32, consumers=2)
        with VramSampler() as sampler:
            elapsed = server.serve(requests)
        res = server.results
        by_id = {r["id"]: r for r in res}
        ok = [r for r in res if r["status"] == "ok"]
        lat = sorted(r["latency_ms"] for r in ok)
        clean = [r for r in ok if r["kind"] in ("tensor", "valid_jpeg")]
        correct = sum(by_id[q["id"]]["prediction"] == labels[q["image"]].item()
                      for q in requests if q["id"] in by_id and by_id[q["id"]] in clean)
        count = lambda key, val: sum(1 for r in res if r[key] == val)  # noqa: E731
        rows.append({
            "experiment": "inference_server", "variant": f"max_batch={max_batch}", "requests": n,
            "answered": len(res), "lost": n - len(res), "duration_s": round(elapsed, 3),
            "throughput_req_s": round(n / elapsed, 1), "batches": server.batches,
            "p50_latency_ms": round(statistics.median(lat), 2) if lat else None,
            "p95_latency_ms": round(lat[int(0.95 * (len(lat) - 1))], 2) if lat else None,
            "ok": len(ok), "corrupt_input": count("status", "corrupt_input"),
            "invalid_input": count("status", "invalid_input"), "invalid_output": count("status", "invalid_output"),
            "fp32_fallback": count("path", "fp32_fallback"), "cpu_fallback": count("path", "cpu_fallback"),
            "clean_accuracy": round(correct / len(clean), 4) if clean else None,
            "producer_blocked_s": round(server.producer_blocked_s, 3),
            "gpu_delta_peak_mb": sampler.delta_mb if sampler.available else None})
        for r in res:
            r["variant"] = f"max_batch={max_batch}"
        request_rows += res
        del server
        release_gpu_memory(device)
    return rows, request_rows


def exp_faults(device, data, quick, out, logger):
    tasks = default_tasks(True)[:3] + [
        TaskSpec("crash_worker", "infer", "mobilenet_v3_small", priority=1, subset=32, fault="crash"),
        TaskSpec("train_corrupt_batch", "train", "mobilenet_v3_small", priority=2, subset=128,
                 fault="corrupt_batch"),
        TaskSpec("train_nan_loss", "train", "mobilenet_v3_small", priority=2, subset=128, fault="nan_loss"),
    ]
    tasks.insert(1, tasks.pop(3))  # crash early so the supervisor must recover mid-batch
    predictor = BurstPredictor(out / "bursts.json")
    results, summary = run_batch(tasks, "process", "fcfs", 2, "cuda", predictor, "cuda-faults", logger,
                                 respawn=True)
    rows = [{"experiment": "faults", "variant": r["name"], "fault": r.get("fault"), "status": r["status"],
             "worker": r.get("worker"), "pid": r.get("pid"), "error": r.get("error", ""),
             "skip_reasons": r.get("skip_reasons", "")} for r in results]
    rows.append({"experiment": "faults", "variant": "SUMMARY", "status": f"{summary['failed']} not ok",
                 "error": f"worker_restarts={summary.get('worker_restarts')}, makespan={summary['makespan_s']}s"})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--only", nargs="*", choices=EXPERIMENTS)
    parser.add_argument("--budget-mb", type=float, default=2000)
    parser.add_argument("--out", default="dev")
    args = parser.parse_args()

    out = out_dir(args.out)
    logger = get_logger("taskmanager", out / "logs" / "taskmanager.log")
    device = get_device("cuda")
    logger.info(f"system: {system_info()}")
    data = {"train": load_cached("train", True), "test": load_cached("test", True)}
    logger.info(f"warmup: {warmup(device):.2f}s")

    for i, name in enumerate(args.only or EXPERIMENTS, 1):
        logger.info(f"=== [{i}/{len(args.only or EXPERIMENTS)}] {name}")
        set_seed(42)
        if name == "admission":
            rows, task_rows = exp_admission(device, data, args.quick, out, logger, args.budget_mb)
            append_csv(out / "q4_admission_tasks.csv", task_rows)
        elif name == "oom":
            rows = exp_oom(device, data, args.quick, logger)
        elif name == "server":
            rows, request_rows = exp_server(device, data, args.quick, logger)
            append_csv(out / "q4_server_requests.csv", request_rows)
        else:
            rows = exp_faults(device, data, args.quick, out, logger)
        for row in rows:
            row["quick"] = args.quick
            logger.info(f"  {row}")
        append_csv(out / "taskmanager.csv", rows)
    logger.info(f"results written to {out}")


if __name__ == "__main__":
    main()
