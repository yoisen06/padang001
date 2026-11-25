"""Run AI tasks with different execution strategies and scheduling policies; record time + VRAM.

Single strategy:
  python src/run_strategies.py --executor thread --policy priority --slots 5 --quick
Experiment suites (Q2):
  python src/run_strategies.py --suite q2-gpu --quick --out quick
  python src/run_strategies.py --suite q2 --repeats 3 --out final
Repeats are interleaved (all configs for repeat 1, then repeat 2, ...) so slow drifts in
temperature or background load do not favour one strategy.
"""
import argparse
import time

from common import append_csv, get_device, get_logger, out_dir, set_seed, system_info, warmup
from metrics import print_table
from scheduler import EXECUTORS, POLICIES, BurstPredictor, run_batch
from tasks import default_tasks

# (executor, policy, slots, device, workload); slots=None -> one slot per task
SUITES = {
    "q2-gpu": [
        ("sequential", "fcfs", 1, "cuda", "gpu"),
        ("sequential", "priority", 1, "cuda", "gpu"),
        ("sequential", "sjf", 1, "cuda", "gpu"),
        ("thread", "fcfs", None, "cuda", "gpu"),
        ("thread", "priority", None, "cuda", "gpu"),
        ("thread", "priority", 2, "cuda", "gpu"),
        ("process", "priority", 2, "cuda", "gpu"),
        ("process", "priority", 3, "cuda", "gpu"),
    ],
    "q2-cpu": [
        ("sequential", "fcfs", 1, "cpu", "cpu"),
        ("thread", "fcfs", 3, "cpu", "cpu"),
        ("process", "fcfs", 3, "cpu", "cpu"),
        ("process", "fcfs", 6, "cpu", "cpu"),
    ],
}
SUITES["q2"] = SUITES["q2-gpu"] + SUITES["q2-cpu"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=sorted(SUITES))
    parser.add_argument("--executor", choices=EXECUTORS, default="sequential")
    parser.add_argument("--policy", choices=POLICIES, default="fcfs")
    parser.add_argument("--slots", type=int, help="workers (default: one per task)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workload", choices=("gpu", "cpu"), help="default follows the device")
    parser.add_argument("--quick", action="store_true", help="small subset, 1 epoch (smoke test)")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--out", default="dev", help="results subfolder (quick / dev / final)")
    args = parser.parse_args()

    out = out_dir(args.out)
    logger = get_logger("strategies", out / "logs" / "strategies.log")
    logger.info(f"system: {system_info()}")

    if args.suite:
        configs = SUITES[args.suite]
    else:
        device = get_device(args.device).type
        configs = [(args.executor, args.policy, args.slots, device,
                    args.workload or ("gpu" if device == "cuda" else "cpu"))]

    predictor = BurstPredictor(out / "bursts.json")
    warmed = set()
    total = len(configs) * args.repeats
    done = 0
    t_suite = time.time()
    for rep in range(1, args.repeats + 1):
        for executor, policy, slots, device_name, workload in configs:
            done += 1
            tasks = default_tasks(args.quick, workload)
            slots = slots or len(tasks)
            if device_name not in warmed and executor != "process":
                logger.info(f"warmup {device_name}: {warmup(get_device(device_name)):.2f}s")
                warmed.add(device_name)
            profile = f"{device_name}-{'quick' if args.quick else workload}"
            logger.info(f"=== [{done}/{total}] repeat {rep}: {executor}-{policy}-{slots} on {device_name}")
            set_seed(42)
            results, summary = run_batch(tasks, executor, policy, slots, device_name,
                                         predictor, profile, logger)
            tag = {"repeat": rep, "quick": args.quick, "workload": workload}
            for r in results:
                r.update(tag)
            summary.update(tag)
            append_csv(out / "tasks.csv", results)
            append_csv(out / "summary.csv", [summary])
            print_table(results, summary)
            elapsed = time.time() - t_suite
            logger.info(f"progress {done}/{total} | elapsed {elapsed:.0f}s | "
                        f"eta {elapsed / done * (total - done):.0f}s")
    logger.info(f"results written to {out}")


if __name__ == "__main__":
    main()
