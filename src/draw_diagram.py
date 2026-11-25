"""Block diagram (Q1): how a Python process/thread reaches the GPU through PyTorch, the CUDA runtime
and the Windows kernel. Output: report/block_diagram.png

Usage: python src/draw_diagram.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from common import ROOT  # noqa: E402

USER, KERNEL, HW = "#E8F0FB", "#FCEBDD", "#E6F4EA"


def box(ax, x, y, w, h, title, body="", color="white", edge="#333", title_size=8.5, body_size=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                fc=color, ec=edge, lw=1.1))
    ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=title_size, weight="bold")
    if body:
        ax.text(x + w / 2, y + h - 4.2, body, ha="center", va="top", fontsize=body_size, linespacing=1.35)


def layer(ax, y, h, label, color):
    ax.add_patch(FancyBboxPatch((0.5, y), 99, h, boxstyle="round,pad=0.2,rounding_size=1",
                                fc=color, ec="#999", lw=0.8, ls="--"))
    ax.text(1.5, y + h - 1.2, label, fontsize=9, weight="bold", color="#555", va="top")


def arrow(ax, p1, p2, n, color="#C44E52", rad=0.0, offset=(0.8, 0.8)):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=11, lw=1.4, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))
    mx, my = (p1[0] + p2[0]) / 2 + offset[0], (p1[1] + p2[1]) / 2 + offset[1]
    ax.text(mx, my, str(n), fontsize=7.5, weight="bold", color="white", ha="center", va="center",
            bbox=dict(boxstyle="circle,pad=0.18", fc=color, ec="none"))


def main():
    fig, ax = plt.subplots(figsize=(14, 10.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    layer(ax, 51, 46.5, "USER SPACE (one Python process; the process executor runs N copies, "
                        "each with its own CUDA context)", USER)
    layer(ax, 23, 26, "KERNEL SPACE (Windows 11)", KERNEL)
    layer(ax, 1, 20, "HARDWARE", HW)

    # user space
    box(ax, 2.5, 74, 30, 20, "Main thread: dispatcher",
        "ready queue (FCFS / Priority / SJF)\nSJF burst prediction (exp. averaging)\n"
        "GpuAdmission: priority semaphore\n+ VRAM budget (atomic acquire)\nsupervisor: respawn crashed worker")
    box(ax, 2.5, 53, 30, 19, "Worker threads T0..Tn",
        "run_task(): train / infer\nvalidate_batch() before GPU\nOOM -> halve batch -> CPU fallback\n"
        "producer/consumer bounded Queue\nLock on shared results")
    box(ax, 34, 66, 11, 10, "GIL", "one interpreter lock;\nevery CUDA launch\nneeds it", color="#FFF4C2")
    box(ax, 47, 53, 22, 41, "PyTorch runtime",
        "autograd engine\n(keeps activations for backward)\n\ncaching allocator\n(VRAM free lists, block reuse,\n"
        "empty_cache() returns blocks)\n\nCUDA streams per thread\n(stream priority -1 / 0)\n\n"
        "cuDNN / cuBLAS kernels\n(+ per-stream workspaces)\n\nautocast (AMP fp16)")
    box(ax, 71, 53, 27.5, 41, "CUDA runtime + user-mode driver",
        "cudart / nvcuda.dll\n\nCUDA context (~105 MB VRAM\nper process measured)\n\n"
        "cudaMalloc / cudaFree\ncudaMemcpyAsync (H2D / D2H)\nkernel launch -> command buffer\n\n"
        "lazy kernel loading\ncudnn.benchmark autotuning")

    # kernel space
    box(ax, 2.5, 25, 18, 19, "Process / thread\nscheduler",
        "\npriority classes\n(ABOVE / NORMAL / BELOW)\nthread priority, quantum,\npreemption", color="white")
    box(ax, 22, 25, 18, 19, "Memory manager",
        "\nvirtual memory, paging\npinned (locked) pages\nfor DMA transfers\nprocess address spaces", color="white")
    box(ax, 41.5, 25, 18, 19, "I/O manager + NTFS",
        "\nfile reads (JPEG)\npage cache (standby list)\nSATA SSD driver", color="white")
    box(ax, 61, 25, 19, 19, "WDDM dxgkrnl",
        "\nGPU scheduler: time-slices\ncontexts of all processes\nVidMm: video memory manager\n"
        "(can spill VRAM to RAM)", color="white")
    box(ax, 81.5, 25, 17, 19, "NVIDIA kernel-mode\ndriver (KMD)",
        "\nsubmits command buffers\nprograms DMA engines\nhandles interrupts", color="white")

    # hardware
    box(ax, 2.5, 3, 18, 15, "CPU", "i5-11400H\n6 cores / 12 threads", color="white")
    box(ax, 22, 3, 18, 15, "RAM", "24 GB\n(pageable + pinned)", color="white")
    box(ax, 41.5, 3, 18, 15, "Storage", "SATA SSD (D:)\ndataset + cache", color="white")
    box(ax, 61, 3, 8, 15, "PCIe", "bus\n(DMA)", color="white")
    box(ax, 71, 3, 27.5, 15, "GPU  RTX 3050 Laptop",
        "SMs (CUDA cores) run kernels\n4 GB VRAM (~1.1 GB used by desktop)\ncopy engine (DMA)", color="white")

    # numbered flows
    arrow(ax, (17, 53), (50, 44), 1, color="#4C72B0", rad=0.0)          # read file
    arrow(ax, (50, 25), (50, 18), 2, color="#4C72B0")                    # disk DMA
    arrow(ax, (11.5, 25), (11.5, 18), 3, color="#55A868")                # CPU time slice for decode
    arrow(ax, (31, 25), (31, 18), 4, color="#55A868")                    # pinned memory
    arrow(ax, (58, 53), (78, 53), 5, offset=(0, 1.2))                    # pytorch -> runtime
    arrow(ax, (84, 53), (88, 44), 6)                                     # runtime -> KMD
    arrow(ax, (75, 53), (72, 44), 7, color="#8172B3")                    # alloc via VidMm
    arrow(ax, (90, 25), (90, 18), 8)                                     # KMD -> GPU
    arrow(ax, (65, 10.5), (71, 10.5), 9, offset=(0, 1.8))                # PCIe DMA to VRAM
    arrow(ax, (33, 71), (36, 71), 10, color="#DD8452", offset=(0, 2))   # thread waits for GIL

    legend = ("1  worker thread reads JPEG files (system call -> I/O manager, NTFS, page cache)\n"
              "2  SSD -> RAM by DMA; the second read is served from the page cache\n"
              "3  CPU scheduler gives the thread time slices to decode/resize (CPU-bound)\n"
              "4  tensors are placed in pinned (page-locked) RAM so the GPU can DMA them\n"
              "5  PyTorch calls the CUDA runtime: allocate, copy H2D, launch kernels on a stream\n"
              "6  user-mode driver builds command buffers and submits them to the kernel driver\n"
              "7  cudaMalloc (cache miss in PyTorch's allocator) -> WDDM VidMm reserves VRAM\n"
              "8  GPU scheduler time-slices the contexts; kernels execute on the SMs\n"
              "9  copy engine moves data over PCIe between pinned RAM and VRAM\n"
              "10 threads of one process serialize on the GIL before every launch (priority-blind)")
    ax.text(0.8, -1.5, legend, fontsize=7.6, va="top", family="monospace")
    ax.set_title("Block diagram: an AI task's path from a Python thread to the GPU", fontsize=12, weight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.17)
    out = ROOT / "report" / "block_diagram.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
