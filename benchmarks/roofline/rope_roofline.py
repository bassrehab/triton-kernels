"""Roofline analysis for the RoPE kernels.

Times `rope` and `rope_kv_append` across token counts and draws two panels: the roofline
(zoomed to where the points are) and achieved bandwidth against token count. Requires a GPU.

    python benchmarks/roofline/rope_roofline.py --shape llama3-8b \
        --output docs/figures/rope_roofline.png
"""
import argparse
from typing import Dict, List, Optional, Tuple

from benchmarks.bench_rope import SHAPES, bench_case, copy_bandwidth, traffic
from benchmarks.utils import BenchmarkResult, get_gpu_specs

# variant name -> (key in bench_case's result, colour, marker)
SERIES = {"rope": ("rope", "#257de0", "o"), "rope+kv": ("fused", "#f47230", "s")}
ROOFLINE_MIN_T = 256


def plot(points: Dict[str, List[Tuple[int, BenchmarkResult]]], peak_bw: float, copy_bw: float,
         title: str, path: Optional[str]) -> None:
    """Draw the two-panel figure. `points` maps variant name to (T, result) pairs."""
    import matplotlib
    if path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    fig, (ax_r, ax_b) = plt.subplots(1, 2, figsize=(12, 5), dpi=200)

    # subhadipmitra@, 2026-12-30: the shared plot_roofline spans four decades and labels
    # every point, which works for GEMMs that march along the x axis. RoPE's points all
    # sit at two fixed intensities, so there they pile up into one unreadable blob. Zoom
    # the roofline in, and show the T dependence in a second panel.
    ai = [0.3, 2.0]
    ax_r.loglog(ai, [peak_bw * a for a in ai], color=ink, lw=2, label="roofline (peak bandwidth)")
    ax_r.loglog(ai, [copy_bw * a for a in ai], color=muted, lw=1.5, ls="--",
                label="plain copy, measured")
    lowest = peak_bw
    for name, (_, color, marker) in SERIES.items():
        pts = [(T, r) for T, r in points[name] if T >= ROOFLINE_MIN_T]
        xs = [r.arithmetic_intensity for _, r in pts]
        ys = [r.achieved_tflops * 1000 for _, r in pts]
        lowest = min([lowest] + ys)
        ax_r.scatter(xs, ys, color=color, marker=marker, s=60, edgecolors="white",
                     linewidths=1.5, zorder=3, label=name)
        # The two variants sit side by side, so label one to the left and one to the right.
        side = 1 if name == "rope" else -1
        for (T, _), x, y in zip(pts, xs, ys):
            ax_r.annotate(f"T={T}", (x, y), xytext=(10 * side, 0), textcoords="offset points",
                          ha="left" if side > 0 else "right", va="center", fontsize=8, color=muted,
                          bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax_r.set_xlim(*ai)
    ax_r.set_ylim(lowest * 0.6, peak_bw * ai[1] * 1.3)
    # Plain numbers on the few ticks that matter; matplotlib's default minor labels on a
    # range this narrow come out as "3 x 10^-1".
    for axis, ticks in ((ax_r.xaxis, [0.3, 0.5, 1.0, 2.0]), (ax_r.yaxis, [200, 500, 1000, 2000, 4000])):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    ax_r.set_xlabel("Arithmetic intensity (FLOPs/byte)", color=ink)
    ax_r.set_ylabel("Performance (GFLOPS)", color=ink)
    ax_r.set_title(f"Roofline, zoomed (T >= {ROOFLINE_MIN_T})", color=ink, fontsize=11)
    ax_r.text(0.03, 0.03, "Smaller T falls below this range (launch-bound).",
              transform=ax_r.transAxes, fontsize=8, color=muted)
    ax_r.legend(loc="upper left", fontsize=8, frameon=False)

    tokens = [T for T, _ in points["rope"]]
    for name, (_, color, marker) in SERIES.items():
        ax_b.plot(tokens, [r.achieved_bandwidth_gb_s for _, r in points[name]], color=color,
                  marker=marker, lw=2, ms=7, mec="white", mew=1.5, label=name)
    ax_b.axhline(peak_bw, color=ink, lw=1.5)
    ax_b.axhline(copy_bw, color=muted, lw=1.5, ls="--")
    ax_b.text(tokens[0], peak_bw, f"theoretical peak, {peak_bw:.0f} GB/s", va="bottom",
              fontsize=8, color=muted)
    ax_b.text(tokens[0], copy_bw, f"plain copy, measured, {copy_bw:.0f} GB/s", va="top",
              fontsize=8, color=muted)
    ax_b.set_xscale("log", base=2)
    ax_b.set_xticks(tokens)
    ax_b.set_xticklabels([str(T) for T in tokens])
    ax_b.set_ylim(0, peak_bw * 1.12)
    ax_b.set_xlabel("Tokens (T)", color=ink)
    ax_b.set_ylabel("Achieved bandwidth (GB/s)", color=ink)
    ax_b.set_title("Achieved bandwidth vs tokens", color=ink, fontsize=11)
    ax_b.legend(loc="center right", fontsize=8, frameon=False)

    for ax in (ax_r, ax_b):
        ax.grid(True, which="major", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
    fig.suptitle(title, color=ink, fontsize=12, fontweight="bold")
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        print(f"Saved roofline plot to: {path}")
    else:
        plt.show()
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="llama3-8b", choices=list(SHAPES))
    ap.add_argument("--tokens", default="1,32,256,1024,4096,16384")
    ap.add_argument("--output", default=None, help="PNG path (e.g. docs/figures/rope_roofline.png)")
    args = ap.parse_args()

    specs = get_gpu_specs()
    copy_bw = copy_bandwidth()
    HQ, HK, D, R = SHAPES[args.shape]
    points: Dict[str, List[Tuple[int, BenchmarkResult]]] = {name: [] for name in SERIES}
    for T in (int(t) for t in args.tokens.split(",")):
        ms, tr = bench_case(T, HQ, HK, D, R), traffic(T, HQ, HK, D, R)
        # subhadipmitra@, 2026-12-30: intensity does not depend on T, so each variant keeps
        # one x position (rope+kv sits lower: it also moves V, with no extra FLOPs) and T
        # only moves its points up towards the bandwidth line.
        for name, nbytes in (("rope", tr.rope_bytes), ("rope+kv", tr.fused_bytes)):
            t_ms = ms[SERIES[name][0]]
            r = BenchmarkResult(name=f"{name} T={T}", mean_ms=t_ms, std_ms=0.0, min_ms=t_ms,
                                max_ms=t_ms, flops=tr.flops, bytes_accessed=nbytes)
            # Not BenchmarkResult's own format: its "+-" would show a spread we never measured.
            print(f"  {r.name}: {r.mean_ms:.4f} ms | {r.achieved_bandwidth_gb_s:.0f} GB/s "
                  f"| AI={r.arithmetic_intensity:.2f}")
            points[name].append((T, r))

    plot(points, specs.memory_bandwidth_gb_s, copy_bw,
         f"RoPE on {specs.name} - {args.shape}", args.output)


if __name__ == "__main__":
    main()
