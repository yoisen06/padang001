"""Fine-tune one reference model per architecture and save it for the inference tasks.

Usage: python src/train_reference.py [--epochs 5]
"""
import argparse

from common import ARCHS, MODEL_DIR, RESULTS_DIR, append_csv, get_device, reference_path, set_seed, warmup
from tasks import TaskSpec, run_task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    set_seed(42)
    device = get_device(args.device)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    warmup(device)

    rows = []
    for arch in ARCHS:
        spec = TaskSpec(f"reference_{arch}", "train", arch, epochs=args.epochs)
        result = run_task(spec, device, save_to=reference_path(arch))
        print(f"{arch}: status={result['status']} acc={result.get('accuracy')} "
              f"time={result['duration_s']}s {result['error']}")
        rows.append(result)

    out = RESULTS_DIR / "reference_models.csv"
    out.unlink(missing_ok=True)
    append_csv(out, rows)


if __name__ == "__main__":
    main()
