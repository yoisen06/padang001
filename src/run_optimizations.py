"""Q3: reduce the VRAM footprint and avoid redundant computation; measure each change.

Experiments (all on the GPU, one process):
  batch_size     working-set size: batch 8..64 -> peak VRAM vs time
  precision      fp32 vs mixed precision (AMP fp16) for training and inference
  grad_mode      autograd vs no_grad vs inference_mode when collecting inference outputs
  allocator      PyTorch caching allocator (free-list reuse) vs empty_cache() after every free
                 (every allocation becomes a cudaMalloc call to the driver); reserved vs allocated
  result_cache   memoizing inference results for repeated requests; FIFO / LRU / OPT replacement
                 (simulated hit ratios for several sizes + real timing)
  feature_cache  frozen backbone: recompute features every epoch vs compute once and cache
  concurrent_amp 5 concurrent threads with fp32 vs AMP (shared VRAM footprint)

Usage:
  python src/run_optimizations.py --quick --out quick
  python src/run_optimizations.py --out final
"""
import argparse
import random
import time
from collections import OrderedDict

import torch
import torch.nn.functional as F

from common import (CLASSES, VramSampler, append_csv, build_model, cuda_sync, get_device, get_logger, load_cached, mb,
                    out_dir, reference_path, release_gpu_memory, set_seed, system_info, to_input, warmup)
from scheduler import BurstPredictor, run_batch
from tasks import TaskSpec, default_tasks, run_task


def measured(device, fn) -> dict:
    """Run fn() and report its time and the VRAM it allocated on top of what was already allocated."""
    release_gpu_memory(device)
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    t0 = time.perf_counter()
    extra = fn() or {}
    cuda_sync(device)
    row = {"duration_s": round(time.perf_counter() - t0, 3),
           "peak_alloc_mb": mb(torch.cuda.max_memory_allocated(device) - base),
           "peak_reserved_mb": mb(torch.cuda.max_memory_reserved(device))}
    row.update(extra)
    release_gpu_memory(device)
    return row


def task_row(r: dict) -> dict:
    keys = ["status", "duration_s", "peak_alloc_mb", "peak_reserved_mb", "throughput_img_s", "accuracy", "error"]
    return {k: r.get(k) for k in keys}


# ---------------------------------------------------------------- experiments

def exp_batch_size(device, data, quick):
    rows = []
    for bs in (8, 16, 32, 64):
        spec = TaskSpec(f"train_resnet18_bs{bs}", "train", "resnet18", batch_size=bs,
                        epochs=1 if quick else 2, subset=128 if quick else None)
        rows.append({"experiment": "batch_size", "variant": f"batch={bs}", **task_row(run_task(spec, device, data))})
    return rows


def exp_precision(device, data, quick):
    rows = []
    for arch in ("resnet18", "mobilenet_v3_small"):
        for amp in (False, True):
            tag = f"{arch}, {'amp_fp16' if amp else 'fp32'}"
            train = TaskSpec(f"train_{arch}", "train", arch, epochs=1 if quick else 2, amp=amp,
                             subset=128 if quick else None)
            infer = TaskSpec(f"infer_{arch}", "infer", arch, batch_size=64, epochs=2 if quick else 10, amp=amp)
            rows.append({"experiment": "precision_train", "variant": tag, "arch": arch,
                         **task_row(run_task(train, device, data))})
            rows.append({"experiment": "precision_infer", "variant": tag, "arch": arch,
                         **task_row(run_task(infer, device, data))})
    return rows


def exp_grad_mode(device, data, quick):
    images = data["test"][0][: 64 if quick else 96]
    model = build_model("resnet18").to(device).eval()
    model.load_state_dict(torch.load(reference_path("resnet18"), map_location=device))
    contexts = {"autograd (no guard)": torch.enable_grad, "no_grad": torch.no_grad,
                "inference_mode": torch.inference_mode}
    rows = []
    for name, ctx in contexts.items():
        def run():
            outputs = []  # keeping outputs alive keeps their autograd graph (and activations) alive
            with ctx():
                for i in range(0, len(images), 32):
                    outputs.append(model(to_input(images[i:i + 32], device)))
            cuda_sync(device)
            return {"images": len(images), "requires_grad": outputs[0].requires_grad}
        rows.append({"experiment": "grad_mode", "variant": name, **measured(device, run)})
    del model
    return rows


def exp_allocator(device, data, quick):
    rows = []
    n, size = (50 if quick else 200), 32 * 2**20  # 32 MB blocks

    for variant, flush in (("caching allocator (reuse)", False), ("empty_cache after each free", True)):
        release_gpu_memory(device)
        before = torch.cuda.memory_stats(device).get("segment.all.allocated", 0)
        t0 = time.perf_counter()
        for _ in range(n):
            block = torch.empty(size, dtype=torch.uint8, device=device)
            block.fill_(1)
            del block
            if flush:
                torch.cuda.empty_cache()
        cuda_sync(device)
        dt = time.perf_counter() - t0
        driver_calls = torch.cuda.memory_stats(device).get("segment.all.allocated", 0) - before
        rows.append({"experiment": "allocator", "variant": variant, "duration_s": round(dt, 4),
                     "per_alloc_us": round(dt / n * 1e6, 1), "allocations": n, "cudaMalloc_calls": driver_calls})

    # What the allocator keeps after a task finishes when the cache is NOT released
    release_gpu_memory(device)
    spec = TaskSpec("train_resnet18", "train", "resnet18", epochs=1, subset=128 if quick else 256)
    run_task(spec, device, data, release_cache=False)
    stats = torch.cuda.memory_stats(device)
    rows.append({"experiment": "allocator", "variant": "after task, cache kept",
                 "allocated_after_mb": mb(torch.cuda.memory_allocated(device)),
                 "reserved_after_mb": mb(torch.cuda.memory_reserved(device)),
                 "inactive_split_mb": mb(stats.get("inactive_split_bytes.all.current", 0))})
    release_gpu_memory(device)
    rows.append({"experiment": "allocator", "variant": "after release_gpu_memory()",
                 "allocated_after_mb": mb(torch.cuda.memory_allocated(device)),
                 "reserved_after_mb": mb(torch.cuda.memory_reserved(device))})
    return rows


class FIFOCache:
    def __init__(self, capacity):
        self.capacity, self.data = capacity, OrderedDict()

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if key not in self.data and len(self.data) >= self.capacity:
            self.data.popitem(last=False)  # evict the oldest insertion
        self.data[key] = value


class LRUCache(FIFOCache):
    def get(self, key):
        if key in self.data:
            self.data.move_to_end(key)  # mark as most recently used
        return self.data.get(key)


def opt_hits(requests, capacity):
    """Belady's optimal policy: evict the entry whose next use is farthest away (needs the future)."""
    next_use, last = [0] * len(requests), {}
    for i in range(len(requests) - 1, -1, -1):
        next_use[i] = last.get(requests[i], float("inf"))
        last[requests[i]] = i
    cache, hits = {}, 0  # key -> index of its next use
    for i, key in enumerate(requests):
        if key in cache:
            hits += 1
        elif len(cache) >= capacity:
            victim = max(cache, key=cache.get)
            del cache[victim]
        cache[key] = next_use[i]
    return hits


def zipf_requests(n_items, n_requests, s=1.0, seed=7):
    rng = random.Random(seed)
    ids = list(range(n_items))
    rng.shuffle(ids)  # popular images are spread over all classes
    weights = [1 / (rank + 1) ** s for rank in range(n_items)]
    return rng.choices(ids, weights=weights, k=n_requests)


def exp_result_cache(device, data, quick):
    images, labels = data["test"]
    requests = zipf_requests(len(images), 300 if quick else 2000)
    rows = []
    for cap in (8, 16, 32, 64, 128):
        for policy in ("FIFO", "LRU"):
            cache = (FIFOCache if policy == "FIFO" else LRUCache)(cap)
            hits = 0
            for key in requests:
                if cache.get(key) is not None:
                    hits += 1
                else:
                    cache.put(key, 1)
            rows.append({"experiment": "cache_policy_sim", "variant": f"{policy}-{cap}", "capacity": cap,
                         "policy": policy, "hit_ratio": round(hits / len(requests), 4)})
        rows.append({"experiment": "cache_policy_sim", "variant": f"OPT-{cap}", "capacity": cap, "policy": "OPT",
                     "hit_ratio": round(opt_hits(requests, cap) / len(requests), 4)})

    model = build_model("mobilenet_v3_small").to(device).eval()
    model.load_state_dict(torch.load(reference_path("mobilenet_v3_small"), map_location=device))
    reference = {}
    with torch.inference_mode():
        for key in set(requests):
            reference[key] = model(to_input(images[key:key + 1], device)).argmax(1).item()
        for variant, cache in (("no cache", None), ("FIFO-32", FIFOCache(32)), ("LRU-32", LRUCache(32))):
            hits = mismatches = 0
            cuda_sync(device)
            t0 = time.perf_counter()
            for key in requests:
                pred = cache.get(key) if cache else None
                if pred is not None:
                    hits += 1
                else:
                    pred = model(to_input(images[key:key + 1], device)).argmax(1).item()
                    if cache:
                        cache.put(key, pred)
                mismatches += pred != reference[key]
            dt = time.perf_counter() - t0
            rows.append({"experiment": "result_cache", "variant": variant, "duration_s": round(dt, 3),
                         "requests": len(requests), "gpu_inferences": len(requests) - hits,
                         "hit_ratio": round(hits / len(requests), 4),
                         "avg_latency_ms": round(dt / len(requests) * 1000, 3), "wrong_answers": mismatches})
    del model
    return rows


def exp_feature_cache(device, data, quick):
    tr_x, tr_y = data["train"]
    te_x, te_y = data["test"]
    if quick:
        tr_x, tr_y = tr_x[:128], tr_y[:128]
    epochs = 1 if quick else 3
    rows = []

    full = TaskSpec("train_resnet18_full", "train", "resnet18", epochs=epochs, subset=128 if quick else None)
    rows.append({"experiment": "feature_cache", "variant": f"full fine-tune, {epochs} ep",
                 **task_row(run_task(full, device, data))})

    def backbone_and_head():
        backbone = build_model("resnet18")
        head = torch.nn.Linear(backbone.fc.in_features, len(CLASSES))
        backbone.fc = torch.nn.Identity()
        return backbone.to(device).eval(), head.to(device)

    @torch.no_grad()
    def features(backbone, x):
        return torch.cat([backbone(to_input(x[i:i + 64], device)) for i in range(0, len(x), 64)])

    def train_head(head, feats, labels, n_epochs):
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
        y = labels.to(device)
        for _ in range(n_epochs):
            for idx in torch.randperm(len(feats), device=device).split(32):
                loss = F.cross_entropy(head(feats[idx]), y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

    def accuracy(backbone, head):
        with torch.no_grad():
            pred = head(features(backbone, te_x)).argmax(1).cpu()
        return round((pred == te_y).float().mean().item(), 4)

    def recompute_every_epoch():
        backbone, head = backbone_and_head()
        for _ in range(epochs):
            train_head(head, features(backbone, tr_x), tr_y, 1)
        return {"backbone_passes": epochs, "accuracy": accuracy(backbone, head)}

    def compute_once(n_epochs):
        def run():
            backbone, head = backbone_and_head()
            feats = features(backbone, tr_x)  # 813 x 512 floats = 1.6 MB, kept on the GPU
            train_head(head, feats, tr_y, n_epochs)
            return {"backbone_passes": 1, "cached_feature_mb": mb(feats.numel() * feats.element_size()),
                    "accuracy": accuracy(backbone, head)}
        return run

    rows.append({"experiment": "feature_cache", "variant": f"frozen, recompute every epoch, {epochs} ep",
                 **measured(device, recompute_every_epoch)})
    rows.append({"experiment": "feature_cache", "variant": f"frozen, cached features, {epochs} ep",
                 **measured(device, compute_once(epochs))})
    rows.append({"experiment": "feature_cache", "variant": f"frozen, cached features, {epochs * 10} ep",
                 **measured(device, compute_once(epochs * 10))})
    return rows


def exp_concurrent_amp(device, data, quick, out, logger):
    """'selective' applies AMP only to ResNet-18: the precision experiment shows MobileNetV3 (depthwise
    convolutions) gets slower in fp16 on this GPU, so the policy is chosen from measurements."""
    rows = []
    predictor = BurstPredictor(out / "bursts.json")
    for variant in ("fp32", "amp_all", "amp_selective"):
        tasks = default_tasks(quick)
        for t in tasks:
            t.amp = variant == "amp_all" or (variant == "amp_selective" and t.arch == "resnet18")
        set_seed(42)
        results, summary = run_batch(tasks, "thread", "priority", len(tasks), "cuda", predictor,
                                     "cuda-opt", logger, data=data)
        rows.append({"experiment": "concurrent_amp", "variant": f"thread x5, {variant}",
                     "duration_s": summary["makespan_s"], "peak_alloc_mb": summary.get("process_peak_alloc_mb"),
                     "peak_reserved_mb": summary.get("process_peak_reserved_mb"),
                     "gpu_delta_peak_mb": summary.get("gpu_delta_peak_mb"),
                     "high_prio_avg_turnaround_s": summary["high_prio_avg_turnaround_s"],
                     "failed": summary["failed"]})
    return rows


EXPERIMENTS = ["batch_size", "precision", "grad_mode", "allocator", "result_cache", "feature_cache",
               "concurrent_amp"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--only", nargs="*", choices=EXPERIMENTS)
    parser.add_argument("--out", default="dev")
    args = parser.parse_args()

    out = out_dir(args.out)
    logger = get_logger("optimizations", out / "logs" / "optimizations.log")
    device = get_device("cuda")
    logger.info(f"system: {system_info()}")
    data = {"train": load_cached("train", True), "test": load_cached("test", True)}
    logger.info(f"warmup: {warmup(device):.2f}s")

    selected = args.only or EXPERIMENTS
    total, done = len(selected) * args.repeats, 0
    for rep in range(1, args.repeats + 1):
        for name in selected:
            done += 1
            logger.info(f"=== [{done}/{total}] repeat {rep}: {name}")
            set_seed(42)
            with VramSampler() as sampler:
                if name == "concurrent_amp":
                    rows = exp_concurrent_amp(device, data, args.quick, out, logger)
                else:
                    rows = globals()[f"exp_{name}"](device, data, args.quick)
            for row in rows:
                row.update(repeat=rep, quick=args.quick)
                logger.info(f"  {row}")
            append_csv(out / "optimizations.csv", rows)
            logger.info(f"  device-wide GPU peak during '{name}': {sampler.peak_mb} MB "
                        f"(before {sampler.baseline_mb} MB)")
    logger.info(f"results written to {out / 'optimizations.csv'}")


if __name__ == "__main__":
    main()
