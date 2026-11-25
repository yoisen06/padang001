"""Turn the CSV results into PNG charts and Markdown tables for the report.

Usage: python src/make_charts.py [results subfolder, default: final]
Output: results/<out>/charts/*.png and results/<out>/report_tables.md
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from common import RESULTS_DIR  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
GPU_ORDER = ["sequential-fcfs-1", "sequential-priority-1", "sequential-sjf-1", "thread-fcfs-5",
             "thread-priority-5", "thread-priority-2", "process-priority-2", "process-priority-3"]
CPU_ORDER = ["sequential-fcfs-1", "thread-fcfs-3", "process-fcfs-3", "process-fcfs-6"]
COLORS = {"sequential": "#4C72B0", "thread": "#DD8452", "process": "#55A868"}


def color_of(strategy):
    return COLORS.get(strategy.split("-")[0], "#8172B3")


def save(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / f"{name}.png")
    plt.close(fig)
    print("chart:", name)


def mean_std(df, keys, cols):
    g = df.groupby(keys, sort=False)[cols]
    return g.mean(), g.std().fillna(0)


def md_table(df: pd.DataFrame, floatfmt=2) -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].round(floatfmt)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join("" if pd.isna(v) else str(v).replace("|", "→") for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


# ---------------------------------------------------------------- Q2

def q2_charts(folder, charts, tables):
    path = folder / "summary.csv"
    if not path.exists():
        return
    s = pd.read_csv(path)
    gpu, cpu = s[s.device_kind == "cuda"], s[s.device_kind == "cpu"]
    cols = ["makespan_s", "avg_waiting_s", "avg_turnaround_s", "high_prio_avg_turnaround_s", "gpu_delta_peak_mb"]

    if not gpu.empty:
        m, sd = mean_std(gpu, "strategy", cols)
        order = [o for o in GPU_ORDER if o in m.index]
        m, sd = m.loc[order], sd.loc[order]
        extra = gpu.groupby("strategy")[["startup_s"]].mean().reindex(order) if "startup_s" in gpu else None
        t = m.reset_index()
        t.insert(1, "runs", gpu.groupby("strategy").size().reindex(order).values)
        t["makespan_std"] = sd["makespan_s"].values
        if extra is not None:
            t["process_startup_s"] = extra["startup_s"].values
        tables.append(("Q2 - GPU strategies (mean over repeats)", md_table(t)))

        seq = [o for o in order if o.startswith("sequential")]
        fig, ax = plt.subplots(figsize=(7, 3.4))
        metrics = ["avg_waiting_s", "avg_turnaround_s", "high_prio_avg_turnaround_s"]
        labels = ["avg waiting", "avg turnaround", "urgent (prio 0) turnaround"]
        w = 0.25
        for i, pol in enumerate(seq):
            xs = [j + (i - 1) * w for j in range(len(metrics))]
            ax.bar(xs, m.loc[pol, metrics], w, yerr=sd.loc[pol, metrics], capsize=3,
                   label=pol.split("-")[1].upper())
        ax.set_xticks(range(len(metrics)), labels)
        ax.set_ylabel("seconds")
        ax.set_title("Non-preemptive scheduling of the same 5 GPU tasks (sequential executor)")
        ax.legend()
        save(fig, charts, "q2_scheduling_policies")

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for ax, col, title in zip(axes, ["makespan_s", "high_prio_avg_turnaround_s", "gpu_delta_peak_mb"],
                                  ["makespan (s)", "urgent-task turnaround (s)", "peak extra VRAM (MB)"]):
            ax.barh(order, m[col], xerr=sd[col], color=[color_of(o) for o in order], capsize=3)
            ax.set_title(title)
            ax.invert_yaxis()
        for ax in axes[1:]:
            ax.set_yticklabels([])
        fig.suptitle("Q2 - concurrent (threads) vs parallel (processes) on one RTX 3050 (4 GB)")
        save(fig, charts, "q2_gpu_strategies")

    if not cpu.empty:
        m, sd = mean_std(cpu, "strategy", ["makespan_s", "high_prio_avg_turnaround_s", "avg_turnaround_s"])
        order = [o for o in CPU_ORDER if o in m.index]
        m, sd = m.loc[order], sd.loc[order]
        t = m.reset_index()
        t["makespan_std"] = sd["makespan_s"].values
        tables.append(("Q2 - CPU strategies (mean over repeats)", md_table(t)))
        fig, axes = plt.subplots(1, 2, figsize=(9, 3))
        for ax, col, title in zip(axes, ["makespan_s", "high_prio_avg_turnaround_s"],
                                  ["makespan (s)", "urgent-task turnaround (s)"]):
            ax.barh(order, m[col], xerr=sd[col], color=[color_of(o) for o in order], capsize=3)
            ax.set_title(title)
            ax.invert_yaxis()
        axes[1].set_yticklabels([])
        fig.suptitle("Q2 - CPU parallelism (i5-11400H, 6 cores / 12 threads)")
        save(fig, charts, "q2_cpu_strategies")

    tpath = folder / "tasks.csv"
    if tpath.exists():
        t = pd.read_csv(tpath)
        t = t[(t.repeat == 1) & (t.device.astype(str).str.startswith("cuda"))]
        show = [o for o in ["sequential-fcfs-1", "sequential-priority-1", "thread-priority-5", "process-priority-2"]
                if o in set(t.strategy)]
        if show:
            fig, axes = plt.subplots(len(show), 1, figsize=(8, 1.5 * len(show) + 0.6), sharex=True)
            axes = [axes] if len(show) == 1 else axes
            prio_color = {0: "#C44E52", 1: "#DD8452", 2: "#4C72B0"}
            for ax, strat in zip(axes, show):
                rows = t[t.strategy == strat].sort_values("name")
                for i, r in enumerate(rows.itertuples()):
                    ax.barh(i, r.duration_s, left=r.waiting_s, color=prio_color.get(r.priority, "grey"))
                ax.set_yticks(range(len(rows)), rows.name, fontsize=7)
                ax.set_title(strat, fontsize=8, loc="left")
            axes[-1].set_xlabel("seconds since all tasks were submitted (red = priority 0, blue = training)")
            fig.suptitle("Task timelines (repeat 1)")
            save(fig, charts, "q2_timelines")

        full = pd.read_csv(tpath)
        gpu_tasks = full[full.device.astype(str).str.startswith("cuda")]
        if not gpu_tasks.empty:
            pv = gpu_tasks.pivot_table(index="name", columns="strategy", values="duration_s", aggfunc="mean")
            pv = pv[[c for c in GPU_ORDER if c in pv.columns]].round(2).reset_index()
            tables.append(("Q2 - per-task duration on the GPU (s, mean); shows slowdown under sharing", md_table(pv)))


# ---------------------------------------------------------------- Q3

def q3_charts(folder, charts, tables):
    path = folder / "optimizations.csv"
    if not path.exists():
        return
    o = pd.read_csv(path)

    def agg(exp, cols):
        d = o[o.experiment == exp]
        cols = [c for c in cols if c in d.columns]
        return d.groupby("variant", sort=False)[cols].mean()

    bs = agg("batch_size", ["duration_s", "peak_alloc_mb", "peak_reserved_mb", "throughput_img_s", "accuracy"])
    if not bs.empty:
        tables.append(("Q3 - batch size (ResNet-18 training)", md_table(bs.reset_index())))
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        ax.bar(bs.index, bs.peak_alloc_mb, color="#4C72B0", label="peak allocated VRAM (MB)")
        ax.set_ylabel("MB")
        ax2 = ax.twinx()
        ax2.plot(bs.index, bs.throughput_img_s, "o-", color="#C44E52", label="throughput (img/s)")
        ax2.set_ylabel("images / s")
        ax2.grid(False)
        ax.set_title("Batch size = working-set size: memory vs throughput")
        fig.legend(loc="upper left", bbox_to_anchor=(0.12, 0.88), fontsize=7)
        save(fig, charts, "q3_batch_size")

    for exp, title in (("precision_train", "training (2 epochs)"), ("precision_infer", "inference (10 passes)")):
        p = agg(exp, ["duration_s", "peak_alloc_mb", "throughput_img_s", "accuracy"])
        if not p.empty:
            tables.append((f"Q3 - precision, {title}", md_table(p.reset_index())))
    pt, pi = agg("precision_train", ["duration_s", "peak_alloc_mb"]), agg("precision_infer", ["duration_s", "peak_alloc_mb"])
    if not pt.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        for ax, col, ttl in zip(axes, ["peak_alloc_mb", "duration_s"], ["peak allocated VRAM (MB)", "time (s)"]):
            x = range(len(pt))
            ax.bar([i - 0.2 for i in x], pt[col], 0.4, label="training")
            ax.bar([i + 0.2 for i in x], pi[col].reindex(pt.index), 0.4, label="inference")
            ax.set_xticks(list(x), [v.replace("mobilenet_v3_small", "MobileNetV3").replace("resnet18", "ResNet-18")
                                    .replace(", ", "\n") for v in pt.index], fontsize=7)
            ax.set_title(ttl)
        axes[0].legend()
        fig.suptitle("Mixed precision (AMP fp16) vs fp32")
        save(fig, charts, "q3_precision")

    gm = agg("grad_mode", ["peak_alloc_mb", "duration_s"])
    if not gm.empty:
        tables.append(("Q3 - inference grad mode (outputs kept)", md_table(gm.reset_index())))
        fig, ax = plt.subplots(figsize=(6, 2.6))
        ax.barh(gm.index, gm.peak_alloc_mb, color=["#C44E52", "#55A868", "#4C72B0"])
        ax.set_xlabel("peak allocated VRAM (MB)")
        ax.set_title("Keeping inference outputs: autograd vs no-grad")
        ax.invert_yaxis()
        save(fig, charts, "q3_grad_mode")

    al = o[o.experiment == "allocator"]
    if not al.empty:
        cols = [c for c in ["per_alloc_us", "cudaMalloc_calls", "allocated_after_mb", "reserved_after_mb",
                            "inactive_split_mb"] if c in al.columns]
        tables.append(("Q3 - caching allocator", md_table(al.groupby("variant", sort=False)[cols].mean().reset_index())))

    sim = o[o.experiment == "cache_policy_sim"]
    if not sim.empty:
        piv = sim.groupby(["capacity", "policy"]).hit_ratio.mean().unstack()
        tables.append(("Q3 - result cache hit ratio (simulated, Zipf requests)", md_table(piv.reset_index(), 3)))
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for pol, style in (("FIFO", "s--"), ("LRU", "o-"), ("OPT", "^:")):
            if pol in piv:
                ax.plot(piv.index, piv[pol], style, label=pol)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("cache capacity (entries)")
        ax.set_ylabel("hit ratio")
        ax.set_title("Replacement policy for the inference result cache")
        ax.legend()
        save(fig, charts, "q3_cache_policies")
    rc = agg("result_cache", ["duration_s", "gpu_inferences", "hit_ratio", "avg_latency_ms", "wrong_answers"])
    if not rc.empty:
        tables.append(("Q3 - result cache, real run", md_table(rc.reset_index(), 3)))

    fc = agg("feature_cache", ["duration_s", "peak_alloc_mb", "accuracy", "backbone_passes"])
    if not fc.empty:
        tables.append(("Q3 - avoiding recomputation of frozen-backbone features", md_table(fc.reset_index())))
        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        ax.barh(fc.index, fc.duration_s, color="#55A868")
        for i, (d, a) in enumerate(zip(fc.duration_s, fc.accuracy)):
            ax.text(d, i, f"  acc {a:.2f}", va="center", fontsize=7)
        ax.set_xlabel("time (s)")
        ax.set_title("Compute once and cache vs recompute")
        ax.invert_yaxis()
        save(fig, charts, "q3_feature_cache")

    ca = agg("concurrent_amp", ["duration_s", "gpu_delta_peak_mb", "peak_reserved_mb", "high_prio_avg_turnaround_s"])
    if not ca.empty:
        tables.append(("Q3 - 5 concurrent threads: precision policy", md_table(ca.reset_index())))


# ---------------------------------------------------------------- Q4

def q4_charts(folder, charts, tables):
    path = folder / "taskmanager.csv"
    if not path.exists():
        return
    q = pd.read_csv(path)
    ad = q[q.experiment == "admission"].dropna(axis=1, how="all")
    if not ad.empty:
        cols = [c for c in ["variant", "makespan_s", "high_prio_avg_turnaround_s", "avg_turnaround_s",
                            "gpu_delta_peak_mb", "admission_max_in_use_mb", "failed_or_rejected", "statuses"]
                if c in ad.columns]
        tables.append(("Q4 - admission control", md_table(ad[cols])))
        fig, axes = plt.subplots(1, 2, figsize=(10, 2.8))
        for ax, col, ttl in zip(axes, ["gpu_delta_peak_mb", "high_prio_avg_turnaround_s"],
                                ["peak extra VRAM (MB)", "urgent-task turnaround (s)"]):
            ax.barh(ad.variant, ad[col], color="#8172B3")
            ax.set_title(ttl)
            ax.invert_yaxis()
        axes[1].set_yticklabels([])
        fig.suptitle("Q4 - GPU admission control (priority semaphore + VRAM budget)")
        save(fig, charts, "q4_admission")
    oom = q[q.experiment == "oom_recovery"].dropna(axis=1, how="all")
    if not oom.empty:
        tables.append(("Q4 - OOM recovery", md_table(oom[[c for c in ["variant", "final_status", "final_device",
                       "final_batch", "fallback", "attempts", "total_s"] if c in oom.columns]])))
    sv = q[q.experiment == "inference_server"].dropna(axis=1, how="all")
    if not sv.empty:
        cols = [c for c in ["variant", "requests", "answered", "lost", "throughput_req_s", "batches",
                            "p50_latency_ms", "p95_latency_ms", "ok", "corrupt_input", "invalid_input",
                            "invalid_output", "fp32_fallback", "cpu_fallback", "clean_accuracy",
                            "producer_blocked_s"] if c in sv.columns]
        tables.append(("Q4 - inference server (producer/consumer)", md_table(sv[cols])))
        fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
        axes[0].bar(sv.variant, sv.throughput_req_s, color="#4C72B0")
        axes[0].set_title("throughput (requests/s)")
        axes[1].bar([v + "\np50" for v in sv.variant], sv.p50_latency_ms, color="#55A868")
        axes[1].bar([v + "\np95" for v in sv.variant], sv.p95_latency_ms, color="#C44E52")
        axes[1].set_title("latency (ms)")
        fig.suptitle("Q4 - inference server: no batching vs dynamic batching")
        save(fig, charts, "q4_server")
    fa = q[q.experiment == "faults"].dropna(axis=1, how="all")
    if not fa.empty:
        tables.append(("Q4 - injected failures in the process pool",
                       md_table(fa[[c for c in ["variant", "fault", "status", "worker", "error", "skip_reasons"]
                                    if c in fa.columns]])))


def io_chart(charts, tables):
    path = RESULTS_DIR / "io_benchmark.csv"
    if not path.exists():
        return
    io = pd.read_csv(path)
    tables.append(("I/O - reading and decoding images vs loading the tensor cache", md_table(io, 3)))
    fig, ax = plt.subplots(figsize=(6, 2.4))
    for i, r in enumerate(io.itertuples()):
        ax.barh(i, r.raw_read_s, color="#4C72B0", label="file read (I/O)" if i == 0 else None)
        ax.barh(i, r.raw_decode_resize_s, left=r.raw_read_s, color="#DD8452",
                label="JPEG decode + resize (CPU)" if i == 0 else None)
        ax.barh(i + 0.4, r.cache_load_s, 0.3, color="#55A868", label="load tensor cache" if i == 0 else None)
    ax.set_yticks([i + 0.2 for i in range(len(io))], io.split)
    ax.set_xlabel("seconds")
    ax.legend(fontsize=7)
    ax.set_title("Where data-loading time goes")
    save(fig, charts, "io_benchmark")


def main():
    folder = RESULTS_DIR / (sys.argv[1] if len(sys.argv) > 1 else "final")
    charts = folder / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    tables: list[tuple[str, str]] = []
    for fn in (q2_charts, q3_charts, q4_charts):
        try:
            fn(folder, charts, tables)
        except Exception as exc:  # one broken chart must not stop the others
            print(f"WARNING {fn.__name__}: {type(exc).__name__}: {exc}")
    io_chart(charts, tables)
    text = "\n\n".join(f"### {title}\n\n{table}" for title, table in tables)
    (folder / "report_tables.md").write_text(f"# Measured results ({folder.name})\n\n{text}\n", encoding="utf-8")
    print(f"tables: {folder / 'report_tables.md'}")


if __name__ == "__main__":
    main()
