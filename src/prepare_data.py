"""Decode every image once, resize to 224x224, and store the result as a uint8 tensor cache.

Also measures where the time goes when images are loaded from disk:
  read_s   = file I/O (bytes from disk / OS page cache)
  decode_s = JPEG/PNG decoding + resize on the CPU
and compares that with loading the prepared cache. Bad files are flagged, not fatal.

Usage: python src/prepare_data.py
"""
import io
import time

import numpy as np
import torch
from PIL import Image, ImageOps
from tqdm import tqdm

from common import (CACHE_DIR, CLASSES, IMG_SIZE, RAW_DIR, RESULTS_DIR, ARCHS, append_csv,
                    build_model, system_info)

LOW_RES_PX = 100


def process_split(split: str) -> tuple[dict, list[dict]]:
    files = sorted(p for p in (RAW_DIR / split).rglob("*") if p.is_file())
    images, labels, names, sizes, issues = [], [], [], [], []
    read_s = decode_s = 0.0
    for path in tqdm(files, desc=f"cache {split}", unit="img", disable=None):
        cls = path.parent.name
        try:
            t0 = time.perf_counter()
            raw = path.read_bytes()
            t1 = time.perf_counter()
            with Image.open(io.BytesIO(raw)) as img:
                img = img.convert("RGB")
                size = img.size
                img = ImageOps.fit(img, (IMG_SIZE, IMG_SIZE), Image.BILINEAR)
                arr = np.asarray(img, dtype=np.uint8).copy()
            t2 = time.perf_counter()
        except Exception as exc:  # corrupt / unreadable file -> flag and skip
            issues.append({"split": split, "file": str(path.relative_to(RAW_DIR)),
                           "issue": "unreadable", "detail": repr(exc)})
            continue
        read_s += t1 - t0
        decode_s += t2 - t1
        if min(size) < LOW_RES_PX:
            issues.append({"split": split, "file": str(path.relative_to(RAW_DIR)),
                           "issue": "low_resolution", "detail": f"{size[0]}x{size[1]}"})
        images.append(torch.from_numpy(arr).permute(2, 0, 1))
        labels.append(CLASSES.index(cls))
        names.append(str(path.relative_to(RAW_DIR)))
        sizes.append(size)

    blob = {"images": torch.stack(images), "labels": torch.tensor(labels),
            "files": names, "orig_sizes": sizes, "classes": CLASSES}
    cache_file = CACHE_DIR / f"{split}.pt"
    torch.save(blob, cache_file)

    t0 = time.perf_counter()
    torch.load(cache_file)
    load_s = time.perf_counter() - t0

    stats = {
        "split": split, "images": len(images), "skipped": len(files) - len(images),
        "raw_read_s": round(read_s, 3), "raw_decode_resize_s": round(decode_s, 3),
        "raw_total_s": round(read_s + decode_s, 3), "cache_load_s": round(load_s, 3),
        "speedup_x": round((read_s + decode_s) / load_s, 1),
        "cache_mb": round(cache_file.stat().st_size / 2**20, 1),
    }
    return stats, issues


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("System:", system_info())

    all_stats, all_issues = [], []
    for split in ("train", "test"):
        stats, issues = process_split(split)
        all_stats.append(stats)
        all_issues += issues
        print(stats)

    io_csv = RESULTS_DIR / "io_benchmark.csv"
    io_csv.unlink(missing_ok=True)
    append_csv(io_csv, all_stats)
    issues_csv = RESULTS_DIR / "data_issues.csv"
    issues_csv.unlink(missing_ok=True)
    append_csv(issues_csv, all_issues)
    print(f"{len(all_issues)} flagged files -> {issues_csv}")

    # Download pretrained weights now so parallel workers never race to download them.
    for arch in ARCHS:
        build_model(arch)
        print(f"pretrained weights ready: {arch}")


if __name__ == "__main__":
    main()
