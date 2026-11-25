"""Diagnostic: cost of cuDNN autotuning (cudnn.benchmark) on the first vs later calls."""
import sys
import time

import torch

from common import build_model, cuda_sync, get_device

device = get_device()
torch.backends.cudnn.benchmark = sys.argv[1] == "on"
model = build_model("mobilenet_v3_small").to(device).eval()
for bs in (1, 32):
    x = torch.randn(bs, 3, 224, 224, device=device)
    with torch.inference_mode():
        for i in range(3):
            t0 = time.perf_counter()
            model(x)
            cuda_sync(device)
            print(f"benchmark={sys.argv[1]} bs={bs} call{i + 1}: {(time.perf_counter() - t0) * 1000:.1f} ms")
