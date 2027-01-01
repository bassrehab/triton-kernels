"""Benchmark decode attention over a paged KV cache against PyTorch baselines.

Every baseline gets the cache in the form it is best at, so the comparison errs in their
favour:
  - torch matmul: GQA-aware matmul + softmax on a pre-gathered, contiguous KV. Reads K and V
    once, like the kernel. The strongest PyTorch baseline.
  - torch SDPA: `scaled_dot_product_attention` on a contiguous KV already expanded to one
    head per query head, which is the layout it needs.
  - torch paged: gathers the pages, then runs the matmul baseline. What using PyTorch on a
    paged cache actually costs per decode step.
  - flash-attn: `flash_attn_func`, when the package is installed.

A cache of 8-bit or 4-bit codes is timed with `--kv-bits`. The PyTorch baselines then get
the dequantized values in FP16, so every variant computes the same attention and only the
storage differs. `--compare-formats` times the kernel on all three formats side by side.
`--compare-mixes` does the same for K and V in different formats, including a banded 4-bit K.
`--compare-layouts` times coded V in the usual layout against the tokens-last one.

    python benchmarks/bench_decode_attention.py
    python benchmarks/bench_decode_attention.py --kv-bits 4
    python benchmarks/bench_decode_attention.py --compare-formats
    python benchmarks/bench_decode_attention.py --compare-mixes
    python benchmarks/bench_decode_attention.py --compare-layouts
    python benchmarks/bench_decode_attention.py --sweep-splits --shapes llama3-8b
    python benchmarks/bench_decode_attention.py --sweep-splits --k8v4-last --out sweep.json
"""
import argparse
import json
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.testing

from benchmarks.bench_rope import copy_bandwidth
from benchmarks.utils import get_gpu_specs
from triton_kernels.decode_attention import _BLOCK_G, decode_attention, default_num_splits, quantize_kv

try:
    from flash_attn import flash_attn_func
except Exception:  # not installed, or built for another torch / CUDA
    flash_attn_func = None

# (q_heads, kv_heads, head_dim)
SHAPES = {
    "llama3-8b": (32, 8, 128),      # GQA 4:1
    "llama3-70b": (64, 8, 128),     # GQA 8:1
    "llama2-7b": (32, 32, 128),     # no GQA
}
L_SWEEP = [2048, 8192, 32768, 131072]
BLOCK_SIZE = 16                     # vLLM's default cache block size
EXPANDED_KV_BUDGET = 12e9           # bytes; skip the SDPA baseline when its expanded KV exceeds this


QPARAM_BYTES = 4                    # FP16 step and offset per cached token and KV head
FORMAT_NAMES = {0: "FP16", 8: "8-bit", 4: "4-bit"}


def traffic(B: int, HQ: int, HK: int, D: int, L: int, bits: int = 0) -> Tuple[int, int]:
    """(bytes that must move, FLOPs) for one decode step: K and V read once, q in, out out.

    `bits` is 0 for an FP16 cache, or the code width. A coded cache also reads the step
    and offset of every token.
    """
    per_token = D * 2 if bits == 0 else D * bits // 8 + QPARAM_BYTES
    return 2 * B * L * HK * per_token + 2 * B * HQ * D * 2, 4 * B * HQ * L * D


def quantize_cache(cache: torch.Tensor, bits: int, chunk_blocks: int = 8192):
    """`quantize_kv` over a large cache, a few thousand blocks at a time to bound memory.

    Returns (codes, qparams, values): `values` is the FP16 cache the codes stand for, which
    is what the baselines read.
    """
    codes, qparams = [], []
    for i in range(0, cache.shape[0], chunk_blocks):
        part = cache[i:i + chunk_blocks]
        c, qp = quantize_kv(part, bits)
        if bits == 4:
            c_all = torch.stack([c & 0xF, c >> 4], dim=-1).flatten(-2)
        else:
            c_all = c
        part.copy_(c_all.float() * qp[..., :1].float() + qp[..., 1:].float())       # dequantize in place
        codes.append(c)
        qparams.append(qp)
    return torch.cat(codes), torch.cat(qparams), cache


def make_case(B: int, HQ: int, HK: int, D: int, L: int, layout: str, dev: str = "cuda"):
    """Queries and an FP16 paged cache holding B sequences of L tokens each."""
    torch.manual_seed(0)
    blocks_per_seq = triton.cdiv(L, BLOCK_SIZE)
    num_blocks = B * blocks_per_seq
    # subhadipmitra@, 2026-12-30: scattered by default. A serving cache hands out blocks as
    # sequences grow, so one sequence's pages are spread over the cache; sequential pages
    # would flatter every variant that reads through the block table.
    order = torch.randperm(num_blocks) if layout == "scattered" else torch.arange(num_blocks)
    table = order.view(B, blocks_per_seq).to(dev)
    q = torch.randn(B, HQ, D, device=dev, dtype=torch.float16)
    k_cache = torch.randn(num_blocks, BLOCK_SIZE, HK, D, device=dev, dtype=torch.float16)
    v_cache = torch.randn(num_blocks, BLOCK_SIZE, HK, D, device=dev, dtype=torch.float16)
    return q, k_cache, v_cache, table, torch.full((B,), L, device=dev)


def contiguous_kv(cache: torch.Tensor, table: torch.Tensor, L: int) -> torch.Tensor:
    """Gather one sequence's pages in order: (B, kv_heads, L, D)."""
    B, blocks_per_seq = table.shape
    pages = cache[table.reshape(-1)]                                  # (B * blocks, block_size, HK, D)
    return pages.view(B, blocks_per_seq * cache.shape[1], *cache.shape[2:])[:, :L].transpose(1, 2).contiguous()


def torch_matmul(q: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, scale: float) -> torch.Tensor:
    """GQA-aware attention on contiguous (B, kv_heads, L, D) K and V. FP32 softmax."""
    B, HQ, D = q.shape
    HK = kc.shape[1]
    qg = q.view(B, HK, HQ // HK, D)
    p = torch.softmax(torch.matmul(qg, kc.transpose(-1, -2)).float() * scale, dim=-1)
    return torch.matmul(p.to(vc.dtype), vc).view(B, HQ, D)


def bench_case(B: int, HQ: int, HK: int, D: int, L: int, layout: str = "scattered", dev: str = "cuda",
               num_splits: Optional[int] = None, baselines: bool = True, bits: int = 0) -> Dict[str, float]:
    """Time every variant for one shape. Milliseconds keyed by variant; NaN where one cannot run."""
    q, k_cache, v_cache, table, lens = make_case(B, HQ, HK, D, L, layout, dev)
    scale = D ** -0.5
    if bits == 0:
        variants: Dict[str, Callable[[], torch.Tensor]] = {
            "ours": lambda: decode_attention(q, k_cache, v_cache, table, lens, max_seq_len=L, num_splits=num_splits),
        }
    else:
        # subhadipmitra@, 2026-12-30: k_cache and v_cache become the dequantized values, so
        # the baselines below attend over exactly what the codes stand for.
        k_codes, k_qp, k_cache = quantize_cache(k_cache, bits)
        v_codes, v_qp, v_cache = quantize_cache(v_cache, bits)
        variants = {
            "ours": lambda: decode_attention(q, k_codes, v_codes, table, lens, max_seq_len=L, num_splits=num_splits,
                                             k_qparams=k_qp, v_qparams=v_qp),
        }
        if not baselines:
            del k_cache, v_cache
    kc = vc = ke = ve = None
    if baselines:
        kc, vc = contiguous_kv(k_cache, table, L), contiguous_kv(v_cache, table, L)
        variants["torch_matmul"] = lambda: torch_matmul(q, kc, vc, scale)
        variants["torch_paged"] = lambda: torch_matmul(
            q, contiguous_kv(k_cache, table, L), contiguous_kv(v_cache, table, L), scale)
        if 2 * B * HQ * L * D * 2 <= EXPANDED_KV_BUDGET:
            group = HQ // HK
            ke = kc.repeat_interleave(group, dim=1) if group > 1 else kc
            ve = vc.repeat_interleave(group, dim=1) if group > 1 else vc
            variants["torch_sdpa"] = lambda: F.scaled_dot_product_attention(q[:, :, None, :], ke, ve)[:, :, 0]
        if flash_attn_func is not None:
            kf, vf = kc.transpose(1, 2).contiguous(), vc.transpose(1, 2).contiguous()     # (B, L, HK, D)
            variants["flash_attn"] = lambda: flash_attn_func(q[:, None], kf, vf)[:, 0]

    out: Dict[str, float] = {}
    reference = None
    for name, fn in variants.items():
        try:
            y = fn()                         # also triggers compilation and autotune before timing
            # subhadipmitra@, 2026-12-30: check every variant against the first one before
            # timing it. A baseline that computes something else makes the speedup meaningless.
            reference = y if reference is None else reference
            torch.testing.assert_close(y.float(), reference.float(), rtol=3e-2, atol=3e-2)
            out[name] = triton.testing.do_bench(fn)
        except Exception as error:           # an optional baseline that cannot run here
            if name == "ours":
                raise
            print(f"    ({name} skipped at L={L}: {type(error).__name__})")
            out[name] = float("nan")
    return out


# (label, K bits, K band, V bits). The band is the number of K elements kept at 8 bits.
MIXES = [
    ("FP16", 0, 0, 0),
    ("K8 V8", 8, 0, 8),
    ("K8 V4", 8, 0, 4),
    ("K4b64 V4", 4, 64, 4),
    ("K4b32 V4", 4, 32, 4),
    ("K4 V4", 4, 0, 4),
]


def row_bytes(D: int, bits: int, band: int = 0) -> int:
    """Bytes one cached token of one KV head takes in a format, with its step and offset."""
    if bits == 0:
        return 2 * D
    return band + (D - band) * bits // 8 + QPARAM_BYTES * (2 if band else 1)


def bench_mixes(B: int, HQ: int, HK: int, D: int, L: int, layout: str = "scattered",
                dev: str = "cuda") -> Dict[str, Tuple[float, int]]:
    """Time the kernel with K and V in different formats. (milliseconds, K + V bytes per token and head) by label."""
    q, k_cache, v_cache, table, lens = make_case(B, HQ, HK, D, L, layout, dev)

    def coded(cache: torch.Tensor, bits: int, band: int = 0):
        if bits == 0:
            return cache, None
        parts = [quantize_kv(cache[i:i + 8192], bits, band=band) for i in range(0, cache.shape[0], 8192)]
        return torch.cat([c for c, _ in parts]), torch.cat([qp for _, qp in parts])

    out: Dict[str, Tuple[float, int]] = {}
    for label, k_bits, k_band, v_bits in MIXES:
        if k_band and D < 2 * k_band:
            continue
        kc, kq = coded(k_cache, k_bits, k_band)
        vc, vq = coded(v_cache, v_bits)
        ms = triton.testing.do_bench(
            lambda: decode_attention(q, kc, vc, table, lens, max_seq_len=L, k_qparams=kq, v_qparams=vq))
        out[label] = (ms, row_bytes(D, k_bits, k_band) + row_bytes(D, v_bits))
        del kc, kq, vc, vq
    return out


def bench_layouts(B: int, HQ: int, HK: int, D: int, L: int, layout: str = "scattered",
                  dev: str = "cuda") -> Dict[str, Tuple[float, ...]]:
    """Time each mix with V in the usual layout and tokens last. (ms,) for FP16, else (usual ms, tokens-last ms)."""
    q, k_cache, v_cache, table, lens = make_case(B, HQ, HK, D, L, layout, dev)

    def coded(cache: torch.Tensor, bits: int, band: int = 0):
        parts = [quantize_kv(cache[i:i + 8192], bits, band=band) for i in range(0, cache.shape[0], 8192)]
        return torch.cat([c for c, _ in parts]), torch.cat([qp for _, qp in parts])

    out: Dict[str, Tuple[float, ...]] = {}
    out["FP16"] = (triton.testing.do_bench(
        lambda: decode_attention(q, k_cache, v_cache, table, lens, max_seq_len=L)),)
    for label, k_bits, k_band, v_bits in MIXES[1:]:
        if k_band and D < 2 * k_band:
            continue
        kc, kq = coded(k_cache, k_bits, k_band)
        vc, vq = coded(v_cache, v_bits)
        usual = triton.testing.do_bench(
            lambda: decode_attention(q, kc, vc, table, lens, max_seq_len=L, k_qparams=kq, v_qparams=vq))
        vc = vc.permute(0, 2, 3, 1).contiguous()
        last = triton.testing.do_bench(
            lambda: decode_attention(q, kc, vc, table, lens, max_seq_len=L, k_qparams=kq, v_qparams=vq,
                                     v_tokens_last=True))
        out[label] = (usual, last)
        del kc, kq, vc, vq
    return out


def bench_splits(B: int, HQ: int, HK: int, D: int, L: int, counts, layout: str = "scattered") -> Dict[int, float]:
    """Milliseconds by split count for 8-bit K with 4-bit V stored tokens last."""
    q, k, v, table, lens = make_case(B, HQ, HK, D, L, layout)
    (kc, kq, _), (vc, vq, _) = quantize_cache(k, 8), quantize_cache(v, 4)
    vc = vc.permute(0, 2, 3, 1).contiguous()
    return {c: triton.testing.do_bench(lambda: decode_attention(
        q, kc, vc, table, lens, max_seq_len=L, num_splits=c, k_qparams=kq, v_qparams=vq, v_tokens_last=True))
        for c in counts if c <= triton.cdiv(L, 64)}


def bench_formats(B: int, HQ: int, HK: int, D: int, L: int, layout: str = "scattered",
                  dev: str = "cuda") -> Dict[int, float]:
    """Time the kernel on the same data stored as FP16, 8-bit and 4-bit. Milliseconds keyed by bits."""
    q, k_cache, v_cache, table, lens = make_case(B, HQ, HK, D, L, layout, dev)
    out: Dict[int, float] = {}
    out[0] = triton.testing.do_bench(
        lambda: decode_attention(q, k_cache, v_cache, table, lens, max_seq_len=L))
    for bits in (8, 4):
        # Quantize from the original FP16 data each time, not from the other format's values.
        k_codes, k_qp = zip(*(quantize_kv(k_cache[i:i + 8192], bits) for i in range(0, k_cache.shape[0], 8192)))
        v_codes, v_qp = zip(*(quantize_kv(v_cache[i:i + 8192], bits) for i in range(0, v_cache.shape[0], 8192)))
        kc, kq, vc, vq = torch.cat(k_codes), torch.cat(k_qp), torch.cat(v_codes), torch.cat(v_qp)
        del k_codes, k_qp, v_codes, v_qp
        out[bits] = triton.testing.do_bench(
            lambda: decode_attention(q, kc, vc, table, lens, max_seq_len=L, k_qparams=kq, v_qparams=vq))
        del kc, kq, vc, vq
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="*", default=list(SHAPES), choices=list(SHAPES))
    ap.add_argument("--contexts", default=",".join(map(str, L_SWEEP)))
    ap.add_argument("--batches", default="1,8")
    ap.add_argument("--layout", default="scattered", choices=["scattered", "sequential"])
    ap.add_argument("--sweep-splits", action="store_true", help="time the kernel at each split count")
    ap.add_argument("--k8v4-last", action="store_true",
                    help="with --sweep-splits: 8-bit K and 4-bit V stored tokens last")
    ap.add_argument("--out", default="", help="with --sweep-splits: also write the times as JSON")
    ap.add_argument("--kv-bits", type=int, default=0, choices=[0, 8, 4],
                    help="store K and V as codes of this width (0 = FP16)")
    ap.add_argument("--compare-formats", action="store_true", help="time the kernel on FP16, 8-bit and 4-bit caches")
    ap.add_argument("--compare-mixes", action="store_true",
                    help="time the kernel with K and V in different formats, including a banded 4-bit K")
    ap.add_argument("--compare-layouts", action="store_true",
                    help="time coded V in the usual layout against v_tokens_last")
    args = ap.parse_args()
    bits = args.kv_bits
    contexts = [int(x) for x in args.contexts.split(",")]
    batches = [int(x) for x in args.batches.split(",")]

    specs = get_gpu_specs()
    peak, ceiling = specs.memory_bandwidth_gb_s, copy_bandwidth()
    kv_name = ("K and V in mixed formats" if args.compare_mixes or args.compare_layouts else
               ("FP16, 8-bit and 4-bit" if args.compare_formats else FORMAT_NAMES[bits]) + " KV")
    print(f"{specs.name}  |  triton {triton.__version__}  |  {kv_name}, FP16 queries  |  "
          f"block_size {BLOCK_SIZE}  |  {args.layout} pages")
    print(f"peak {peak:.0f} GB/s, plain copy reaches {ceiling:.0f} GB/s ({100 * ceiling / peak:.0f}%)"
          f"  |  flash-attn {'available' if flash_attn_func else 'not installed'}")

    sweep = []
    for name in args.shapes:
        HQ, HK, D = SHAPES[name]
        for B in batches:
            rows = B * HK * triton.cdiv(HQ // HK, _BLOCK_G)
            print(f"\n{name}  (q_heads={HQ}, kv_heads={HK}, head_dim={D})  batch={B}")
            if args.compare_layouts:
                labels = [m[0] for m in MIXES[1:] if not (m[2] and D < 2 * m[2])]
                print(f"  {'L':>7} | {'FP16 ms':>8} | "
                      + " | ".join(f"{label + ': usual, last, gain':>30}" for label in labels))
                for L in contexts:
                    res = bench_layouts(B, HQ, HK, D, L, args.layout)
                    print(f"  {L:>7} | {res['FP16'][0]:>8.4f} | " + " | ".join(
                        f"{res[label][0]:>11.4f} {res[label][1]:>9.4f} {res[label][0] / res[label][1]:>7.2f}x"
                        for label in labels))
                continue
            if args.compare_mixes:
                labels = [m[0] for m in MIXES if not (m[2] and D < 2 * m[2])]
                print(f"  {'L':>7} | " + " ".join(f"{label:>9}" for label in labels) + "  (ms)  | "
                      + " ".join(f"{label:>9}" for label in labels[1:]) + "  (vs FP16)")
                res = {}
                for L in contexts:
                    res = bench_mixes(B, HQ, HK, D, L, args.layout)
                    print(f"  {L:>7} | " + " ".join(f"{res[label][0]:>9.4f}" for label in labels) + "        | "
                          + " ".join(f"{res['FP16'][0] / res[label][0]:>8.2f}x" for label in labels[1:]))
                print("  K + V bytes per token and KV head: "
                      + ", ".join(f"{label} {res[label][1]} ({res['FP16'][1] / res[label][1]:.2f}x less)"
                                  for label in labels))
                continue
            if args.compare_formats:
                print(f"  {'L':>7} | {'FP16 ms':>8} {'8-bit ms':>9} {'4-bit ms':>9} | {'8-bit':>6} {'4-bit':>6} | "
                      f"{'GB/s FP16':>9} {'8-bit':>6} {'4-bit':>6} | {'%copy FP16':>10} {'8-bit':>6} {'4-bit':>6}")
                for L in contexts:
                    ms = bench_formats(B, HQ, HK, D, L, args.layout)
                    bw = {b: traffic(B, HQ, HK, D, L, b)[0] / (ms[b] * 1e-3) / 1e9 for b in ms}
                    print(f"  {L:>7} | {ms[0]:>8.4f} {ms[8]:>9.4f} {ms[4]:>9.4f} | "
                          f"{ms[0] / ms[8]:>5.2f}x {ms[0] / ms[4]:>5.2f}x | "
                          f"{bw[0]:>9.0f} {bw[8]:>6.0f} {bw[4]:>6.0f} | "
                          f"{100 * bw[0] / ceiling:>9.0f}% {100 * bw[8] / ceiling:>5.0f}% {100 * bw[4] / ceiling:>5.0f}%")
                continue
            if args.sweep_splits:
                counts = [1, 2, 4, 8, 16, 32, 64, 128, 256]
                print(f"  {'L':>7} | " + " ".join(f"{'S=' + str(c):>8}" for c in counts) + " | default  best")
                for L in contexts:
                    if args.k8v4_last:
                        by_count = bench_splits(B, HQ, HK, D, L, counts, args.layout)
                        ms = [by_count.get(c, float("nan")) for c in counts]
                    else:
                        ms = [bench_case(B, HQ, HK, D, L, args.layout, num_splits=c, baselines=False, bits=bits)["ours"]
                              if c <= triton.cdiv(L, 64) else float("nan") for c in counts]
                    sweep.append(dict(shape=name, batch=B, context=L, default=default_num_splits(rows, L),
                                      ms={c: m for c, m in zip(counts, ms) if m == m}))
                    best = min((m, c) for m, c in zip(ms, counts) if m == m)[1]
                    print(f"  {L:>7} | " + " ".join(f"{m:>8.4f}" for m in ms)
                          + f" | S={default_num_splits(rows, L):<5d} S={best}")
                continue
            print(f"  {'L':>7} | {'ours(ms)':>9} {'S':>4} | {'vs matmul':>9} {'vs SDPA':>8} {'vs paged':>9} "
                  f"{'vs flash':>9} | {'GB/s':>6} {'%peak':>6} {'%copy':>6}")
            for L in contexts:
                ms = bench_case(B, HQ, HK, D, L, args.layout, bits=bits)
                nbytes, _ = traffic(B, HQ, HK, D, L, bits)
                bw = nbytes / (ms["ours"] * 1e-3) / 1e9

                def ratio(key: str) -> str:
                    value = ms.get(key, float("nan")) / ms["ours"]
                    return f"{value:.2f}x" if value == value else "n/a"

                print(f"  {L:>7} | {ms['ours']:>9.4f} {default_num_splits(rows, L):>4} | {ratio('torch_matmul'):>9} "
                      f"{ratio('torch_sdpa'):>8} {ratio('torch_paged'):>9} {ratio('flash_attn'):>9} | "
                      f"{bw:>6.0f} {100 * bw / peak:>5.0f}% {100 * bw / ceiling:>5.0f}%")
    if args.out:
        fmt = "k8v4 tokens last" if args.k8v4_last else FORMAT_NAMES[bits]
        with open(args.out, "w") as f:
            json.dump(dict(gpu=specs.name, triton=triton.__version__, torch=torch.__version__, format=fmt,
                           sweep=sweep), f, indent=1)
    if args.compare_layouts:
        print("\nMilliseconds with V codes in the usual layout, with v_tokens_last, and the ratio of the two.")
    elif args.compare_mixes:
        print("\nSpeedups are FP16 time / coded time, same kernel. K4b32 and K4b64 are 4-bit keys with the 32 or "
              "64 slowest-rotating elements kept at 8 bits.")
    elif args.compare_formats:
        print("\nSpeedups are FP16 time / coded time, same kernel. GB/s counts the bytes each format reads, "
              "including 4 bytes of step and offset per cached token.")
    elif not args.sweep_splits:
        print("\nSpeedups are baseline time / our time. matmul, SDPA and flash-attn get a pre-gathered, "
              "contiguous KV; paged includes gathering the pages."
              + ("" if bits == 0 else " The baselines read the dequantized values in FP16."))


if __name__ == "__main__":
    main()
