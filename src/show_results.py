"""Print the mean (and std over repeats) of the main metrics per strategy.

Usage: python src/show_results.py [results subfolder, default: dev]
"""
import sys

import pandas as pd

from common import RESULTS_DIR

COLS = ["makespan_s", "avg_waiting_s", "avg_turnaround_s", "high_prio_avg_turnaround_s",
        "gpu_delta_peak_mb", "startup_s", "failed"]


def main():
    folder = RESULTS_DIR / (sys.argv[1] if len(sys.argv) > 1 else "dev")
    df = pd.read_csv(folder / "summary.csv")
    cols = [c for c in COLS if c in df.columns]
    keys = ["device_kind", "strategy"]
    grouped = df.groupby(keys, sort=False)[cols]
    table = grouped.mean().round(2)
    table.insert(0, "runs", grouped.size())
    if df["repeat"].max() > 1:
        table["makespan_std"] = grouped["makespan_s"].std().round(2)
    pd.set_option("display.width", 200)
    print(table.to_string())


if __name__ == "__main__":
    main()
