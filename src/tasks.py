"""AI task definitions and the function that executes one task.

The same TaskSpec list is used by every execution strategy (sequential, threads, processes),
so differences in the measurements come from the strategy, not from the workload.
"""
import os
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from tqdm import tqdm

from common import CLASSES, IMG_SIZE, build_model, cuda_sync, load_cached, mb, reference_path, to_input


@dataclass
class TaskSpec:
    name: str
    kind: str                # "train" or "infer"
    arch: str                # key of common.ARCHS
    batch_size: int = 32
    epochs: int = 1          # training epochs, or inference passes over the test set
    priority: int = 1        # 0 = highest priority
    amp: bool = False        # mixed precision (float16 autocast)
    subset: int | None = None  # use only the first N images (quick mode)
    lr: float = 3e-4
    fault: str | None = None   # failure injection for Q4: "corrupt_batch", "nan_loss", "crash"


class InvalidDataError(RuntimeError):
    """Raised when a task produces invalid numbers (e.g. NaN loss) and must not report results."""


def validate_batch(x: torch.Tensor, y: torch.Tensor | None = None) -> str | None:
    """Cheap host-side checks before data reaches the GPU. Returns a reason or None if valid.
    A bad label on the GPU would trigger a device-side assert that kills the whole CUDA context,
    so it must be caught here."""
    if x.dim() != 4 or tuple(x.shape[1:]) != (3, IMG_SIZE, IMG_SIZE):
        return f"bad shape {tuple(x.shape)}"
    if x.dtype != torch.uint8 and not torch.isfinite(x).all():
        return "non-finite pixels"
    if y is not None:
        if len(y) != len(x):
            return "label count mismatch"
        if ((y < 0) | (y >= len(CLASSES))).any():
            return "label out of range"
    return None


def default_tasks(quick: bool = False, workload: str = "gpu") -> list[TaskSpec]:
    """Submission (FCFS) order: background training first, then the urgent and offline jobs.

    priority 0 = latency-sensitive inference, 1 = offline batch inference, 2 = background training.
    The "cpu" workload is smaller because training on the CPU is ~10-20x slower.
    """
    if quick:
        return [
            TaskSpec("train_resnet18", "train", "resnet18", epochs=1, priority=2, subset=128),
            TaskSpec("train_mobilenet", "train", "mobilenet_v3_small", epochs=1, priority=2, subset=128),
            TaskSpec("infer_batch_resnet18", "infer", "resnet18", epochs=1, priority=0, subset=64),
            TaskSpec("infer_realtime_mobilenet", "infer", "mobilenet_v3_small", batch_size=1,
                     epochs=1, priority=0, subset=32),
            TaskSpec("infer_offline_resnet18", "infer", "resnet18", batch_size=64, epochs=2,
                     priority=1, subset=64),
        ]
    if workload == "cpu":
        return [
            TaskSpec("train_resnet18", "train", "resnet18", epochs=1, priority=2, subset=256),
            TaskSpec("train_mobilenet", "train", "mobilenet_v3_small", epochs=1, priority=2, subset=256),
            TaskSpec("infer_batch_resnet18", "infer", "resnet18", epochs=1, priority=0),
            TaskSpec("infer_realtime_mobilenet", "infer", "mobilenet_v3_small", batch_size=1,
                     epochs=1, priority=0),
            TaskSpec("infer_offline_resnet18", "infer", "resnet18", batch_size=64, epochs=2, priority=1),
        ]
    return [
        TaskSpec("train_resnet18", "train", "resnet18", epochs=3, priority=2),
        TaskSpec("train_mobilenet", "train", "mobilenet_v3_small", epochs=3, priority=2),
        TaskSpec("infer_batch_resnet18", "infer", "resnet18", epochs=10, priority=0),
        TaskSpec("infer_realtime_mobilenet", "infer", "mobilenet_v3_small", batch_size=1,
                 epochs=2, priority=0),
        TaskSpec("infer_offline_resnet18", "infer", "resnet18", batch_size=64, epochs=20, priority=1),
    ]


def _subset(images, labels, n):
    return (images[:n], labels[:n]) if n else (images, labels)


@torch.inference_mode()
def evaluate(model, images, labels, device, batch_size=64, amp=False) -> float:
    model.eval()
    correct = 0
    for i in range(0, len(images), batch_size):
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(to_input(images[i:i + batch_size], device))
        correct += (logits.argmax(1).cpu() == labels[i:i + batch_size]).sum().item()
    return correct / len(images)


def _train(spec, model, device, data, bar_position, save_to):
    tr_x, tr_y = _subset(*data["train"], spec.subset)
    te_x, te_y = _subset(*data["test"], spec.subset)
    use_amp = spec.amp and device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    steps = spec.epochs * ((len(tr_x) + spec.batch_size - 1) // spec.batch_size)
    bar = tqdm(total=steps, desc=spec.name, unit="batch", position=bar_position, leave=False, disable=None)
    processed = step = 0
    skipped: list[str] = []
    loss = None
    for _ in range(spec.epochs):
        model.train()
        order = torch.randperm(len(tr_x))
        for i in range(0, len(order), spec.batch_size):
            step += 1
            idx = order[i:i + spec.batch_size]
            xb, yb = tr_x[idx], tr_y[idx]
            if spec.fault == "corrupt_batch" and step == 2:  # simulated corrupt input
                xb, yb = xb[:, :, :100], yb + 50
            reason = validate_batch(xb, yb)
            if reason:  # skip and flag instead of crashing the task (or the CUDA context)
                skipped.append(f"step {step}: {reason}")
                bar.update(1)
                continue
            x = to_input(xb, device)
            y = yb.to(device, non_blocking=True)
            if spec.fault == "nan_loss" and step == 2:
                x = x * float("nan")
            flip = torch.rand(len(idx), device=device) < 0.5  # augmentation on the device
            x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            # Checking every step would force a GPU->CPU sync each step; every 10th is enough to stop
            # a diverged run early. With AMP the GradScaler already skips steps with inf/NaN gradients.
            if (step % 10 == 0 or step == 2 or step == steps) and not torch.isfinite(loss).item():
                raise InvalidDataError(f"non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            processed += len(idx)
            bar.update(1)
    bar.close()
    if loss is None:
        raise InvalidDataError("every batch was rejected")
    if len(skipped) > steps // 2:
        raise InvalidDataError(f"{len(skipped)}/{steps} batches rejected")
    # Same batch size as training: when OOM recovery shrinks the batch, evaluation must shrink too
    accuracy = evaluate(model, te_x, te_y, device, batch_size=spec.batch_size, amp=use_amp)
    if save_to is not None:
        torch.save(model.state_dict(), save_to)
    return processed, accuracy, round(loss.item(), 4), skipped


@torch.inference_mode()
def _infer(spec, model, device, data, bar_position):
    te_x, te_y = _subset(*data["test"], spec.subset)
    ckpt = reference_path(spec.arch)
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    use_amp = spec.amp and device.type == "cuda"
    steps = spec.epochs * ((len(te_x) + spec.batch_size - 1) // spec.batch_size)
    bar = tqdm(total=steps, desc=spec.name, unit="batch", position=bar_position, leave=False, disable=None)
    processed = correct = 0
    for p in range(spec.epochs):
        for i in range(0, len(te_x), spec.batch_size):
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(to_input(te_x[i:i + spec.batch_size], device))
            if p == 0:
                correct += (logits.argmax(1).cpu() == te_y[i:i + spec.batch_size]).sum().item()
            processed += len(te_x[i:i + spec.batch_size])
            bar.update(1)
    bar.close()
    return processed, correct / len(te_x), None, []


def run_task(spec: TaskSpec, device: torch.device, data: dict | None = None,
             bar_position: int = 0, release_cache: bool = True, save_to=None,
             per_task_memory: bool = True) -> dict:
    """Execute one task and return its measurements. Never raises: failures are reported
    in the 'status' / 'error' fields so the caller (scheduler) can decide what to do.

    per_task_memory=False when several threads share the process: the caching allocator's
    peak counters are process-wide, so they cannot be attributed to one task.
    """
    if data is None:
        pin = device.type == "cuda"
        data = {"train": load_cached("train", pin), "test": load_cached("test", pin)}
    track = device.type == "cuda" and per_task_memory
    if track:
        torch.cuda.reset_peak_memory_stats(device)
        mem_before = torch.cuda.memory_allocated(device)

    result = {**asdict(spec), "device": str(device), "status": "ok", "error": ""}
    start_wall = time.time()
    t0 = time.perf_counter()
    model = None
    try:
        if spec.fault == "crash":
            import multiprocessing
            if multiprocessing.parent_process() is not None:
                os._exit(3)  # simulated hard crash of a worker process (no cleanup, no message)
            raise RuntimeError("simulated crash")
        model = build_model(spec.arch).to(device)
        if spec.kind == "train":
            processed, acc, loss, skipped = _train(spec, model, device, data, bar_position, save_to)
        else:
            processed, acc, loss, skipped = _infer(spec, model, device, data, bar_position)
        cuda_sync(device)
        result.update(images=processed, accuracy=round(acc, 4), final_loss=loss,
                      skipped_batches=len(skipped), skip_reasons="; ".join(skipped))
        if skipped:
            result["status"] = "ok_with_skips"
    except torch.cuda.OutOfMemoryError as exc:
        result.update(status="oom", error=str(exc).splitlines()[0])
    except InvalidDataError as exc:
        result.update(status="invalid_data", error=str(exc))
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
    duration = time.perf_counter() - t0

    result.update(start_wall=start_wall, end_wall=time.time(), duration_s=round(duration, 3))
    if result["status"].startswith("ok"):
        result["throughput_img_s"] = round(result["images"] / duration, 1)
    if track:
        result["peak_alloc_mb"] = mb(torch.cuda.max_memory_allocated(device) - mem_before)
        result["peak_reserved_mb"] = mb(torch.cuda.max_memory_reserved(device))
    del model
    if device.type == "cuda" and release_cache:
        torch.cuda.empty_cache()
    return result
