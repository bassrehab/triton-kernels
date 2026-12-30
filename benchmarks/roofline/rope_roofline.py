"""Roofline analysis for the RoPE kernels.

Times `rope` and `rope_kv_append` across token counts and draws two panels: the roofline
(zoomed to where the points are) and achieved bandwidth against token count. Requires a GPU.

    python benchmarks/roofline/rope_roofline.py --shape llama3-8b \
        --output docs/figures/rope_roofline.png
"""
import argparse
from typing import Dict, List, Tuple

from benchmarks.bench_rope import SHAPES, bench_case, copy_bandwidth, traffic
from benchmarks.utils import BenchmarkResult, get_gpu_specs, plot_bandwidth_panels

# variant name -> (key in bench_case's result, colour, marker)
SERIES = {"rope": ("rope", "#257de0", "o"), "rope+kv": ("fused", "#f47230", "s")}
ROOFLINE_MIN_T = 256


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

    plot_bandwidth_panels(
        points, {name: style[1:] for name, style in SERIES.items()},
        specs.memory_bandwidth_gb_s, copy_bw, f"RoPE on {specs.name} - {args.shape}",
        x_label="Tokens (T)", save_path=args.output, roofline_min_x=ROOFLINE_MIN_T,
        note=f"T below {ROOFLINE_MIN_T} falls below this range (launch-bound).",
    )


if __name__ == "__main__":
    main()
