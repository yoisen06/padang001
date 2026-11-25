"""Map task priority (0 = highest) onto the OS scheduler and the GPU stream scheduler.

Three independent schedulers are involved:
  * process priority class  -> Windows dispatcher (CPU time of the whole process)
  * thread priority          -> Windows dispatcher (CPU time of one thread)
  * CUDA stream priority     -> GPU hardware scheduler (which queued kernels run first)
CPU priority does not influence the GPU; only stream priority does.
Only "above normal" is used as the top level so the rest of the desktop stays responsive.
"""
import ctypes
import os
import sys

import psutil
import torch

IS_WINDOWS = sys.platform == "win32"

_WIN_CLASS = {0: "ABOVE_NORMAL_PRIORITY_CLASS", 1: "NORMAL_PRIORITY_CLASS", 2: "BELOW_NORMAL_PRIORITY_CLASS"}
_POSIX_NICE = {0: 0, 1: 5, 2: 10}  # raising priority needs root on Linux, so only lower it
_WIN_THREAD = {0: 1, 1: 0, 2: -1}  # THREAD_PRIORITY_ABOVE_NORMAL / NORMAL / BELOW_NORMAL


def _level(priority: int) -> int:
    return min(max(priority, 0), 2)


def set_process_priority(priority: int, pid: int | None = None) -> str:
    proc = psutil.Process(pid or os.getpid())
    try:
        if IS_WINDOWS:
            name = _WIN_CLASS[_level(priority)]
            proc.nice(getattr(psutil, name))
            return name
        proc.nice(_POSIX_NICE[_level(priority)])
        return f"nice={proc.nice()}"
    except (psutil.AccessDenied, OSError) as exc:
        return f"unchanged ({exc.__class__.__name__})"


def set_thread_priority(priority: int) -> str:
    if not IS_WINDOWS:
        return "unsupported"
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentThread.restype = ctypes.c_void_p
    value = _WIN_THREAD[_level(priority)]
    ok = kernel32.SetThreadPriority(ctypes.c_void_p(kernel32.GetCurrentThread()), value)
    return f"thread_prio={value}" if ok else "unchanged"


def make_stream(priority: int, device: torch.device):
    """Lower number = higher priority for CUDA streams. Returns None on CPU."""
    if device.type != "cuda":
        return None
    return torch.cuda.Stream(device=device, priority=-1 if _level(priority) == 0 else 0)
