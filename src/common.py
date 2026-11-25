"""Shared helpers: paths, dataset loading, model building, and measurement tools."""
import csv
import logging
import os
import platform
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
MODEL_DIR = DATA_DIR / "models"
RESULTS_DIR = ROOT / "results"

# Keep downloaded weights inside the project folder instead of C:\Users\...\.cache
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))

import torch  # noqa: E402
import torchvision  # noqa: E402

IMG_SIZE = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CLASSES = [
    "ayam_goreng", "ayam_pop", "daging_rendang", "dendeng_batokok", "gulai_ikan",
    "gulai_tambusu", "gulai_tunjang", "telur_balado", "telur_dadar",
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def system_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["gpu_total_mb"] = round(props.total_memory / 2**20)
    return info


def out_dir(name: str) -> Path:
    path = RESULTS_DIR / name
    (path / "logs").mkdir(parents=True, exist_ok=True)
    return path


def get_logger(name: str, log_file: Path) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(processName)s/%(threadName)s] %(message)s", "%H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, encoding="utf-8")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def append_csv(path: Path, rows: list[dict]) -> None:
    """Append rows; if they bring new columns, rewrite the file with the union header."""
    if not rows:
        return
    old_rows, fields = [], []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames or [])
            old_rows = list(reader)
    for row in rows:
        fields += [k for k in row if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(old_rows + rows)


# ---------------------------------------------------------------- data

def load_cached(split: str, pin: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Load the pre-resized uint8 tensors written by prepare_data.py."""
    path = CACHE_DIR / f"{split}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python src/prepare_data.py")
    blob = torch.load(path)
    images, labels = blob["images"], blob["labels"]
    if pin and torch.cuda.is_available():
        images = images.pin_memory()
    return images, labels


def to_input(batch_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    """uint8 NCHW on host -> normalized float on device (normalization runs on the device)."""
    x = batch_u8.to(device, non_blocking=True).float().div_(255)
    return (x - MEAN.to(device)) / STD.to(device)


# ---------------------------------------------------------------- model

ARCHS = {
    "resnet18": (torchvision.models.resnet18, torchvision.models.ResNet18_Weights.DEFAULT),
    "mobilenet_v3_small": (torchvision.models.mobilenet_v3_small,
                           torchvision.models.MobileNet_V3_Small_Weights.DEFAULT),
}


def build_model(arch: str, num_classes: int = len(CLASSES), pretrained: bool = True) -> torch.nn.Module:
    ctor, weights = ARCHS[arch]
    model = ctor(weights=weights if pretrained else None)
    if arch == "resnet18":
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    else:
        last = model.classifier[-1]
        model.classifier[-1] = torch.nn.Linear(last.in_features, num_classes)
    return model


def reference_path(arch: str) -> Path:
    return MODEL_DIR / f"reference_{arch}.pt"


# ---------------------------------------------------------------- measurement

def mb(n_bytes: float) -> float:
    return round(n_bytes / 2**20, 1)


def cuda_sync(device: torch.device) -> None:
    """Wait only for the calling thread's current stream, not for other threads' work."""
    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()


class VramSampler:
    """Samples whole-GPU memory usage through NVML in a background thread.

    torch.cuda.max_memory_allocated() only sees the current process. On Windows (WDDM)
    nvidia-smi cannot report per-process usage, so device-wide sampling is the only way
    to see the combined footprint of several processes.
    """

    def __init__(self, interval: float = 0.05, index: int = 0):
        self.interval, self.index = interval, index
        self.available = False
        self.baseline_mb = self.peak_mb = 0.0
        self._stop = threading.Event()
        self._thread = None

    def _used_mb(self) -> float:
        import pynvml
        return mb(pynvml.nvmlDeviceGetMemoryInfo(self._handle).used)

    def __enter__(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.index)
            self.baseline_mb = self.peak_mb = self._used_mb()
            self.available = True
            self._thread = threading.Thread(target=self._loop, name="vram-sampler", daemon=True)
            self._thread.start()
        except Exception:
            self.available = False
        return self

    def _loop(self):
        while not self._stop.wait(self.interval):
            self.peak_mb = max(self.peak_mb, self._used_mb())

    def __exit__(self, *exc):
        if self.available:
            self._stop.set()
            self._thread.join()
            self.peak_mb = max(self.peak_mb, self._used_mb())
            import pynvml
            pynvml.nvmlShutdown()
        return False

    def current_mb(self) -> float | None:
        return self._used_mb() if self.available else None

    @property
    def delta_mb(self) -> float:
        return round(self.peak_mb - self.baseline_mb, 1)


def release_gpu_memory(device: torch.device) -> None:
    """Return cached blocks to the driver, including the per-(thread, stream) cuBLAS workspaces
    that empty_cache() alone keeps. Without this every new worker thread leaves memory behind."""
    if device.type != "cuda":
        return
    torch.cuda.synchronize(device)
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear is not None:
        clear()
    torch.cuda.empty_cache()


def warmup(device: torch.device) -> float:
    """Create the CUDA context and load kernels once so the first task is not penalized."""
    """CUDA loads kernels lazily on first use, so fp32 and fp16 forward/backward kernels of both
    models are touched once here; otherwise whichever strategy runs first pays that cost."""
    t0 = time.perf_counter()
    if device.type == "cuda":
        # Autotuning costs ~14 s per new input shape on this workload (results/cudnn_benchmark_diag.txt)
        torch.backends.cudnn.benchmark = False
        x = torch.zeros(2, 3, IMG_SIZE, IMG_SIZE, device=device)
        for arch in ARCHS:
            model = build_model(arch).to(device)
            for amp in (False, True):
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    model(x).sum().backward()
                    with torch.inference_mode():
                        model.eval()(x)
                model.train()
            del model
        cuda_sync(device)
        release_gpu_memory(device)
    return time.perf_counter() - t0
