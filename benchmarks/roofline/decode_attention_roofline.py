"""Roofline analysis for decode attention over a paged KV cache.

Times the kernel and two PyTorch baselines across context lengths and draws two panels: the
roofline (zoomed to where the points are) and achieved bandwidth against context length.
Requires a GPU.

    python benchmarks/roofline/decode_attention_roofline.py --shape llama3-8b \
        --output docs/figures/decode_attention_roofline.png

With `--formats` it compares the kernel on FP16, 8-bit and 4-bit caches instead. Each
format is charged the bytes it reads, so a coded cache sits at a higher arithmetic
intensity and its distance below the roofline is the time it spends on instructions.

    python benchmarks/roofline/decode_attention_roofline.py --formats --batch 8 \
        --output docs/figures/decode_attention_formats.png
"""
import argparse
from typing import Dict, List, Tuple

from benchmarks.bench_decode_attention import L_SWEEP, SHAPES, bench_case, bench_formats, traffic
from benchmarks.bench_rope import copy_bandwidth
from benchmarks.utils import BenchmarkResult, get_gpu_specs, plot_bandwidth_panels

# series name -> (key in bench_case's result, colour, marker)
SERIES = {
    "decode_attention": ("ours", "#257de0", "o"),
    "torch matmul": ("torch_matmul", "#f47230", "s"),
    "torch SDPA": ("torch_sdpa", "#00b894", "^"),
}

# series name -> (code width, colour, marker), for --formats
FORMAT_SERIES = {
    "FP16 cache": (0, "#257de0", "o"),
    "8-bit cache": (8, "#f47230", "s"),
    "4-bit cache": (4, "#00b894", "^"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="llama3-8b", choices=list(SHAPES))
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--contexts", default=",".join(map(str, L_SWEEP)))
    ap.add_argument("--output", default=None, help="PNG path (e.g. docs/figures/decode_attention_roofline.png)")
    ap.add_argument("--formats", action="store_true", help="compare FP16, 8-bit and 4-bit caches")
    args = ap.parse_args()

    specs = get_gpu_specs()
    copy_bw = copy_bandwidth()
    HQ, HK, D = SHAPES[args.shape]
    if args.formats:
        fpoints: Dict[str, List[Tuple[int, BenchmarkResult]]] = {name: [] for name in FORMAT_SERIES}
        for L in (int(x) for x in args.contexts.split(",")):
            ms = bench_formats(args.batch, HQ, HK, D, L)
            for name, (bits, _, _) in FORMAT_SERIES.items():
                nbytes, flops = traffic(args.batch, HQ, HK, D, L, bits)
                r = BenchmarkResult(name=f"{name} L={L}", mean_ms=ms[bits], std_ms=0.0, min_ms=ms[bits],
                                    max_ms=ms[bits], flops=flops, bytes_accessed=nbytes)
                print(f"  {r.name}: {r.mean_ms:.4f} ms | {r.achieved_bandwidth_gb_s:.0f} GB/s "
                      f"| AI={r.arithmetic_intensity:.2f}")
                fpoints[name].append((L, r))
        plot_bandwidth_panels(
            fpoints, {name: style[1:] for name, style in FORMAT_SERIES.items()},
            specs.memory_bandwidth_gb_s, copy_bw,
            f"Decode attention by cache format on {specs.name} - {args.shape}, batch {args.batch}",
            x_label="Context length (tokens)", save_path=args.output,
            # One point per format on the roofline panel: at neighbouring context lengths
            # the points of one format nearly coincide and their labels collide.
            roofline_min_x=max(x for x, _ in fpoints["FP16 cache"]),
            note="longest context only; the rest are in the right panel",
        )
        return

    points: Dict[str, List[Tuple[int, BenchmarkResult]]] = {name: [] for name in SERIES}
    for L in (int(x) for x in args.contexts.split(",")):
        ms = bench_case(args.batch, HQ, HK, D, L)
        # subhadipmitra@, 2026-12-30: every variant is charged the same bytes, the ones that
        # have to move (K and V once). A baseline that reads an expanded or re-gathered KV
        # then shows up as lower bandwidth, which is the honest way to compare speeds here.
        nbytes, flops = traffic(args.batch, HQ, HK, D, L)
        for name, (key, _, _) in SERIES.items():
            t_ms = ms.get(key, float("nan"))
            if t_ms != t_ms:
                continue
            r = BenchmarkResult(name=f"{name} L={L}", mean_ms=t_ms, std_ms=0.0, min_ms=t_ms, max_ms=t_ms,
                                flops=flops, bytes_accessed=nbytes)
            print(f"  {r.name}: {r.mean_ms:.4f} ms | {r.achieved_bandwidth_gb_s:.0f} GB/s "
                  f"| AI={r.arithmetic_intensity:.2f}")
            points[name].append((L, r))

    plot_bandwidth_panels(
        {name: pts for name, pts in points.items() if pts},
        {name: style[1:] for name, style in SERIES.items()},
        specs.memory_bandwidth_gb_s, copy_bw,
        f"Decode attention on {specs.name} - {args.shape}, batch {args.batch}",
        x_label="Context length (tokens)", save_path=args.output,
        # Only the kernel on the roofline panel: the baselines sit at the same intensity
        # and their labels would collide. They are compared in the bandwidth panel.
        roofline_series=["decode_attention"],
    )


if __name__ == "__main__":
    main()
