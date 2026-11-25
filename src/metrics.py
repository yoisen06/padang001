"""Scheduling metrics computed from task start/end timestamps."""
import time


def add_schedule_metrics(results: list[dict], batch_start: float) -> None:
    """All tasks are submitted at batch_start (arrival time = 0).

    waiting_s    = time from submission until the task started running
    turnaround_s = time from submission until the task finished
    """
    for r in results:
        r["waiting_s"] = round(r["start_wall"] - batch_start, 3)
        r["turnaround_s"] = round(r["end_wall"] - batch_start, 3)


def summarize(strategy: str, results: list[dict], batch_start: float, batch_end: float,
              sampler=None, extra: dict | None = None) -> dict:
    ok = [r for r in results if str(r["status"]).startswith("ok")]
    high = [r for r in results if r["priority"] == 0]
    summary = {
        "strategy": strategy,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tasks": len(results),
        "failed": len(results) - len(ok),
        "makespan_s": round(batch_end - batch_start, 3),
        "sum_task_time_s": round(sum(r["duration_s"] for r in results), 3),
        "avg_waiting_s": round(sum(r["waiting_s"] for r in results) / len(results), 3),
        "avg_turnaround_s": round(sum(r["turnaround_s"] for r in results) / len(results), 3),
        "high_prio_avg_turnaround_s": round(sum(r["turnaround_s"] for r in high) / len(high), 3) if high else None,
        "max_task_peak_alloc_mb": max((r.get("peak_alloc_mb", 0) for r in results), default=0),
    }
    if sampler is not None and sampler.available:
        summary.update(gpu_used_before_mb=sampler.baseline_mb, gpu_used_peak_mb=sampler.peak_mb,
                       gpu_delta_peak_mb=sampler.delta_mb)
    if extra:
        summary.update(extra)
    return summary


def print_table(results: list[dict], summary: dict) -> None:
    cols = ["name", "status", "priority", "duration_s", "waiting_s", "turnaround_s",
            "peak_alloc_mb", "throughput_img_s", "accuracy"]
    print("\n" + " | ".join(f"{c:>14}" for c in cols))
    for r in results:
        print(" | ".join(f"{str(r.get(c, '')):>14}" for c in cols))
    print("summary:", {k: v for k, v in summary.items() if k != "timestamp"})
