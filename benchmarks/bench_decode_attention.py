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

    python benchmarks/bench_decode_attention.py
    python benchmarks/bench_decode_attention.py --sweep-splits --shapes llama3-8b
"""
import argparse
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.testing

from benchmarks.bench_rope import copy_bandwidth
from benchmarks.utils import get_gpu_specs
from triton_kernels.decode_attention import _BLOCK_G, decode_attention, default_num_splits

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


def traffic(B: int, HQ: int, HK: int, D: int, L: int, elem: int = 2) -> Tuple[int, int]:
    """(bytes that must move, FLOPs) for one decode step: K and V read once, q in, out out."""
    return 2 * B * L * HK * D * elem + 2 * B * HQ * D * elem, 4 * B * HQ * L * D


def make_case(B: int, HQ: int, HK: int, D: int, L: int, layout: str, dev: str = "cuda"):
    """Queries and a paged cache holding B sequences of L tokens each."""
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
               num_splits: Optional[int] = None, baselines: bool = True) -> Dict[str, float]:
    """Time every variant for one shape. Milliseconds keyed by variant; NaN where one cannot run."""
    q, k_cache, v_cache, table, lens = make_case(B, HQ, HK, D, L, layout, dev)
    scale = D ** -0.5
    variants: Dict[str, Callable[[], torch.Tensor]] = {
        "ours": lambda: decode_attention(q, k_cache, v_cache, table, lens, max_seq_len=L, num_splits=num_splits),
    }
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="*", default=list(SHAPES), choices=list(SHAPES))
    ap.add_argument("--contexts", default=",".join(map(str, L_SWEEP)))
    ap.add_argument("--batches", default="1,8")
    ap.add_argument("--layout", default="scattered", choices=["scattered", "sequential"])
    ap.add_argument("--sweep-splits", action="store_true", help="time the kernel at each split count")
    args = ap.parse_args()
    contexts = [int(x) for x in args.contexts.split(",")]
    batches = [int(x) for x in args.batches.split(",")]

    specs = get_gpu_specs()
    peak, ceiling = specs.memory_bandwidth_gb_s, copy_bandwidth()
    print(f"{specs.name}  |  triton {triton.__version__}  |  FP16  |  block_size {BLOCK_SIZE}  |  {args.layout} pages")
    print(f"peak {peak:.0f} GB/s, plain copy reaches {ceiling:.0f} GB/s ({100 * ceiling / peak:.0f}%)"
          f"  |  flash-attn {'available' if flash_attn_func else 'not installed'}")

    for name in args.shapes:
        HQ, HK, D = SHAPES[name]
        for B in batches:
            rows = B * HK * triton.cdiv(HQ // HK, _BLOCK_G)
            print(f"\n{name}  (q_heads={HQ}, kv_heads={HK}, head_dim={D})  batch={B}")
            if args.sweep_splits:
                counts = [1, 2, 4, 8, 16, 32, 64, 128, 256]
                print(f"  {'L':>7} | " + " ".join(f"{'S=' + str(c):>8}" for c in counts) + " | default  best")
                for L in contexts:
                    ms = [bench_case(B, HQ, HK, D, L, args.layout, num_splits=c, baselines=False)["ours"]
                          if c <= triton.cdiv(L, 64) else float("nan") for c in counts]
                    best = min((m, c) for m, c in zip(ms, counts) if m == m)[1]
                    print(f"  {L:>7} | " + " ".join(f"{m:>8.4f}" for m in ms)
                          + f" | S={default_num_splits(rows, L):<5d} S={best}")
                continue
            print(f"  {'L':>7} | {'ours(ms)':>9} {'S':>4} | {'vs matmul':>9} {'vs SDPA':>8} {'vs paged':>9} "
                  f"{'vs flash':>9} | {'GB/s':>6} {'%peak':>6} {'%copy':>6}")
            for L in contexts:
                ms = bench_case(B, HQ, HK, D, L, args.layout)
                nbytes, _ = traffic(B, HQ, HK, D, L)
                bw = nbytes / (ms["ours"] * 1e-3) / 1e9

                def ratio(key: str) -> str:
                    value = ms.get(key, float("nan")) / ms["ours"]
                    return f"{value:.2f}x" if value == value else "n/a"

                print(f"  {L:>7} | {ms['ours']:>9.4f} {default_num_splits(rows, L):>4} | {ratio('torch_matmul'):>9} "
                      f"{ratio('torch_sdpa'):>8} {ratio('torch_paged'):>9} {ratio('flash_attn'):>9} | "
                      f"{bw:>6.0f} {100 * bw / peak:>5.0f}% {100 * bw / ceiling:>5.0f}%")
    print("\nSpeedups are baseline time / our time. matmul, SDPA and flash-attn get a pre-gathered, "
          "contiguous KV; paged includes gathering the pages.")


if __name__ == "__main__":
    main()
