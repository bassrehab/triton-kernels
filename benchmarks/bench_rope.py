"""Benchmark fused RoPE and RoPE + KV append against PyTorch and an unfused pipeline.

Two comparisons, because they answer different questions:
  - vs PyTorch: how much a custom kernel helps overall.
  - vs unfused Triton (`rope`, then a Triton kernel that copies K and V into the cache):
    how much of that comes from fusion, as opposed to just using Triton.

`--coded` times `rope_kv_append` writing the cache as 8-bit or 4-bit codes, against the
same call writing FP16 and against quantizing in PyTorch after an unfused `rope`.

    python benchmarks/bench_rope.py
    python benchmarks/bench_rope.py --shapes llama3-8b --tokens 1,4096
    python benchmarks/bench_rope.py --coded
    python benchmarks/bench_rope.py --banded        # K and V in different formats, with a banded 4-bit K
    python benchmarks/bench_rope.py --tokens-last   # coded V in the usual layout against v_tokens_last
"""
import argparse
from typing import Dict, NamedTuple, Tuple

import torch
import triton
import triton.language as tl
import triton.testing

from benchmarks.utils import get_gpu_specs
from triton_kernels.decode_attention import quantize_kv
from triton_kernels.rope import rope, rope_cos_sin, rope_kv_append

# (num_q_heads, num_kv_heads, head_dim, rotary_dim)
SHAPES = {
    "llama3-8b": (32, 8, 128, 128),     # GQA 4:1
    "llama3-70b": (64, 8, 128, 128),    # GQA 8:1
    "llama2-7b": (32, 32, 128, 128),    # no GQA: K/V as large as Q, best case for fusion
    "gpt-neox-20b": (64, 64, 96, 24),   # partial rotary (25%)
}
T_SWEEP = [1, 32, 256, 1024, 4096, 16384]
BLOCK_SIZE = 16                         # tokens per cache block, where a cache is paged


class Traffic(NamedTuple):
    """Bytes moved and FLOPs for one call."""
    rope_bytes: int
    fused_bytes: int
    unfused_bytes: int
    flops: int


# subhadipmitra@, 2026-12-30: baseline only. The first version of this benchmark used
# index_copy_ for the unfused cache write and showed a 1.6x fusion gain on llama3-8b at
# T=16384, where the traffic ratio allows at most 1.16x. The excess was index_copy_ being
# slow, not fusion. An equally tuned copy kernel makes this a fair comparison.
@triton.autotune(
    configs=[triton.Config({'BLOCK_H': bh}, num_warps=nw)
             for bh, nw in ((4, 1), (4, 2), (8, 2), (8, 4), (16, 4), (32, 8))],
    key=['T_BUCKET', 'NUM_HK', 'D'],
)
@triton.jit
def _kv_copy_kernel(K, V, KCache, VCache, Slots, NUM_HK, stride_t, stride_h, T_BUCKET,
                    D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_H: tl.constexpr):
    """Copy K and V into their cache slots. All four tensors share the same strides."""
    pid_t = tl.program_id(1)
    offs_h = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    mask = (offs_h[:, None] < NUM_HK) & (offs_d[None, :] < D)
    offs = offs_h[:, None] * stride_h + offs_d[None, :]
    slot = tl.load(Slots + pid_t).to(tl.int64)
    k = tl.load(K + pid_t * stride_t + offs, mask=mask, other=0.0)
    v = tl.load(V + pid_t * stride_t + offs, mask=mask, other=0.0)
    tl.store(KCache + slot * stride_t + offs, k, mask=mask)
    tl.store(VCache + slot * stride_t + offs, v, mask=mask)


def kv_copy(k: torch.Tensor, v: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
            slots: torch.Tensor) -> None:
    """Unfused cache append: one launch, for contiguous (T, H, D) inputs and caches."""
    T, HK, D = k.shape
    _kv_copy_kernel[lambda meta: (triton.cdiv(HK, meta['BLOCK_H']), T)](
        k, v, k_cache, v_cache, slots, HK, k.stride(0), k.stride(1),
        triton.next_power_of_2(T), D=D, BLOCK_D=triton.next_power_of_2(D),
    )


def copy_bandwidth(dev: str = "cuda") -> float:
    """Measured GB/s of a plain 1 GB copy: the ceiling a real kernel can reach."""
    x = torch.zeros(2**28, device=dev, dtype=torch.float32)
    y = torch.empty_like(x)
    ms = triton.testing.do_bench(lambda: y.copy_(x))
    return 2 * x.numel() * 4 / (ms * 1e-3) / 1e9


def traffic(T: int, HQ: int, HK: int, D: int, R: int, elem: int = 2, table_elem: int = 4) -> Traffic:
    """Global-memory traffic from the tensor sizes (cos / sin counted once per token)."""
    q, k = T * HQ * D * elem, T * HK * D * elem
    tables = T * R * table_elem                       # cos + sin, R // 2 entries each
    rope_bytes = 2 * q + 2 * k + tables
    fused = rope_bytes + 2 * k                        # plus V read + write
    # subhadipmitra@, 2026-12-30: the unfused path writes rotated K to a temporary and
    # reads it back for the cache copy. Those 2k bytes are all that fusion can save.
    unfused = fused + 2 * k
    return Traffic(rope_bytes, fused, unfused, 3 * T * (HQ + HK) * R)


def torch_tables(cos: torch.Tensor, sin: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """Expand (T, R // 2) tables to the (T, 1, R) form `rope_torch` multiplies by."""
    return (torch.cat((cos, cos), dim=-1)[:, None, :].to(dtype),
            torch.cat((sin, sin), dim=-1)[:, None, :].to(dtype))


def rope_torch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Half-split RoPE the way HF Transformers writes it. Takes `torch_tables` output."""
    R = cos.shape[-1]
    rot, tail = x[..., :R], x[..., R:]
    x1, x2 = rot.chunk(2, dim=-1)
    out = rot * cos + torch.cat((-x2, x1), dim=-1) * sin
    return torch.cat((out, tail), dim=-1) if R < x.shape[-1] else out


def bench_case(T: int, HQ: int, HK: int, D: int, R: int, dev: str = "cuda") -> dict:
    """Time every variant for one shape. Returns milliseconds keyed by variant."""
    torch.manual_seed(0)
    q = torch.randn(T, HQ, D, device=dev, dtype=torch.float16)
    k = torch.randn(T, HK, D, device=dev, dtype=torch.float16)
    v = torch.randn_like(k)
    cos, sin = rope_cos_sin(torch.arange(T, device=dev), R)
    k_cache, v_cache = torch.zeros_like(k), torch.zeros_like(v)
    # subhadipmitra@, 2026-12-30: expand and cast the tables once, outside the timed
    # region. HF does this once per forward pass and reuses it in every layer; redoing it
    # per call added four launches per tensor and inflated our small-T speedups.
    cos_t, sin_t = torch_tables(cos, sin, q.dtype)
    # subhadipmitra@, 2026-12-30: random slots, not arange. A paged cache scatters tokens,
    # and sequential slots would give every variant an unrealistically easy write pattern.
    slots = torch.randperm(T, device=dev)

    def torch_append():
        rope_torch(q, cos_t, sin_t)
        k_cache.index_copy_(0, slots, rope_torch(k, cos_t, sin_t))
        v_cache.index_copy_(0, slots, v)

    def unfused():
        _, k_rot = rope(q, k, cos, sin)
        kv_copy(k_rot, v, k_cache, v_cache, slots)

    variants = {
        "rope": lambda: rope(q, k, cos, sin),
        "rope_torch": lambda: (rope_torch(q, cos_t, sin_t), rope_torch(k, cos_t, sin_t)),
        "fused": lambda: rope_kv_append(q, k, v, cos, sin, k_cache, v_cache, slots),
        "unfused": unfused,
        "torch_append": torch_append,
    }
    out = {}
    for name, fn in variants.items():
        fn()  # trigger compilation and autotune outside the timed region
        out[name] = triton.testing.do_bench(fn)
    return out


QPARAM_BYTES = 4                    # FP16 step and zero per cached token and KV head


def coded_traffic(T: int, HQ: int, HK: int, D: int, R: int, bits: int) -> int:
    """Bytes moved by one append: Q, K, V and the tables in; rotated Q and the cache rows out."""
    row = D * 2 if bits == 0 else D * bits // 8 + QPARAM_BYTES
    return 2 * T * HQ * D * 2 + 2 * T * HK * D * 2 + T * R * 4 + 2 * T * HK * row


def bench_coded_case(T: int, HQ: int, HK: int, D: int, R: int, dev: str = "cuda") -> Dict[str, float]:
    """Time the append for each cache format, and the PyTorch way to get a 4-bit cache. Milliseconds."""
    torch.manual_seed(0)
    q = torch.randn(T, HQ, D, device=dev, dtype=torch.float16)
    k = torch.randn(T, HK, D, device=dev, dtype=torch.float16)
    v = torch.randn_like(k)
    cos, sin = rope_cos_sin(torch.arange(T, device=dev), R)
    slots = torch.randperm(T, device=dev)

    def caches(bits: int):
        if bits == 0:
            return torch.zeros_like(k), torch.zeros_like(v), None, None
        dtype, width = (torch.int8, D) if bits == 8 else (torch.uint8, D // 2)
        codes = lambda: torch.zeros(T, HK, width, device=dev, dtype=dtype)                 # noqa: E731
        qparams = lambda: torch.zeros(T, HK, 2, device=dev, dtype=torch.float16)           # noqa: E731
        return codes(), codes(), qparams(), qparams()

    out: Dict[str, float] = {}
    for bits, name in ((0, "fp16"), (8, "8bit"), (4, "4bit")):
        kc, vc, kq, vq = caches(bits)
        fn = lambda: rope_kv_append(q, k, v, cos, sin, kc, vc, slots, k_qparams=kq, v_qparams=vq)   # noqa: E731
        fn()
        out[name] = triton.testing.do_bench(fn)

    # subhadipmitra@, 2026-12-30: the alternative without this kernel. `rope` is still the
    # Triton kernel, so the difference is only the quantizing and the cache write.
    kc, vc, kq, vq = caches(4)

    def torch_quantize():
        _, k_rot = rope(q, k, cos, sin)
        for rows, cache, qparams in ((k_rot, kc, kq), (v, vc, vq)):
            codes, qp = quantize_kv(rows, 4)
            cache.index_copy_(0, slots, codes)
            qparams.index_copy_(0, slots, qp)

    torch_quantize()
    out["torch_4bit"] = triton.testing.do_bench(torch_quantize)
    return out


# (label, K bits, K band, V bits). The band is the number of K elements kept at 8 bits.
MIXES = [("FP16", 0, 0, 0), ("K8 V4", 8, 0, 4), ("K4b64 V4", 4, 64, 4), ("K4b32 V4", 4, 32, 4), ("K4 V4", 4, 0, 4)]


def bench_mixed_case(T: int, HQ: int, HK: int, D: int, R: int, dev: str = "cuda") -> Dict[str, float]:
    """Time the append with K and V in different formats. Milliseconds by label."""
    torch.manual_seed(0)
    q = torch.randn(T, HQ, D, device=dev, dtype=torch.float16)
    k = torch.randn(T, HK, D, device=dev, dtype=torch.float16)
    v = torch.randn_like(k)
    cos, sin = rope_cos_sin(torch.arange(T, device=dev), R)
    slots = torch.randperm(T, device=dev)

    def cache(bits: int, band: int = 0):
        if bits == 0:
            return torch.zeros_like(k), None
        dtype = torch.int8 if bits == 8 or band else torch.uint8
        width = band + (D - band) * bits // 8
        return (torch.zeros(T, HK, width, device=dev, dtype=dtype),
                torch.zeros(T, HK, 4 if band else 2, device=dev, dtype=torch.float16))

    out: Dict[str, float] = {}
    for label, k_bits, k_band, v_bits in MIXES:
        # A band needs a fully rotated head at least twice as wide as the band.
        if k_band and (R != D or D < 2 * k_band):
            continue
        (kc, kq), (vc, vq) = cache(k_bits, k_band), cache(v_bits)
        fn = lambda: rope_kv_append(q, k, v, cos, sin, kc, vc, slots, k_qparams=kq, v_qparams=vq)   # noqa: E731
        fn()
        out[label] = triton.testing.do_bench(fn)
    return out


def bench_tokens_last_case(T: int, HQ: int, HK: int, D: int, R: int, v_bits: int, slots: torch.Tensor,
                           num_blocks: int, dev: str = "cuda") -> Tuple[float, float]:
    """Append with 8-bit K and coded V into a paged cache. Milliseconds for (the usual layout, tokens last)."""
    torch.manual_seed(0)
    q = torch.randn(T, HQ, D, device=dev, dtype=torch.float16)
    k = torch.randn(T, HK, D, device=dev, dtype=torch.float16)
    v = torch.randn_like(k)
    cos, sin = rope_cos_sin(torch.arange(T, device=dev), R)
    dtype, width = (torch.int8, D) if v_bits == 8 else (torch.uint8, D // 2)
    kc = torch.zeros(num_blocks, BLOCK_SIZE, HK, D, device=dev, dtype=torch.int8)
    kq = torch.zeros(num_blocks, BLOCK_SIZE, HK, 2, device=dev, dtype=torch.float16)
    vq = torch.zeros_like(kq)
    out = []
    for last in (False, True):
        shape = (num_blocks, HK, width, BLOCK_SIZE) if last else (num_blocks, BLOCK_SIZE, HK, width)
        vc = torch.zeros(shape, device=dev, dtype=dtype)
        fn = lambda: rope_kv_append(q, k, v, cos, sin, kc, vc, slots, k_qparams=kq, v_qparams=vq,   # noqa: E731
                                    v_tokens_last=last)
        fn()
        out.append(triton.testing.do_bench(fn))
    return out[0], out[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="*", default=list(SHAPES), choices=list(SHAPES))
    ap.add_argument("--tokens", default=",".join(map(str, T_SWEEP)))
    ap.add_argument("--coded", action="store_true", help="time the append into 8-bit and 4-bit caches")
    ap.add_argument("--banded", action="store_true",
                    help="time the append with K and V in different formats, including a banded 4-bit K")
    ap.add_argument("--tokens-last", action="store_true",
                    help="time the append with coded V in the usual layout against v_tokens_last")
    args = ap.parse_args()

    specs = get_gpu_specs()
    peak = specs.memory_bandwidth_gb_s
    ceiling = copy_bandwidth()
    print(f"{specs.name}  |  triton {triton.__version__}  |  FP16")
    print(f"peak {peak:.0f} GB/s, plain copy reaches {ceiling:.0f} GB/s ({100 * ceiling / peak:.0f}%)")
    if args.tokens_last:
        num_blocks = 16384
        for name in args.shapes:
            HQ, HK, D, R = SHAPES[name]
            print(f"\n{name}  (q_heads={HQ}, kv_heads={HK}, head_dim={D}, rotary_dim={R})  K 8-bit, "
                  f"{num_blocks} blocks of {BLOCK_SIZE}")
            print(f"  {'tokens':>16} | {'V8 usual':>9} {'last':>9} {'cost':>6} | "
                  f"{'V4 usual':>9} {'last':>9} {'cost':>6}  (ms)")
            for T in (int(t) for t in args.tokens.split(",")):
                # Up to 64 tokens: one per sequence, as in decoding. More: whole blocks, as in prefill.
                decode = T <= 64
                if decode:
                    slots = torch.randperm(num_blocks * BLOCK_SIZE, device="cuda")[:T]
                else:
                    blocks = torch.randperm(num_blocks, device="cuda")[:triton.cdiv(T, BLOCK_SIZE)]
                    slots = (blocks[:, None] * BLOCK_SIZE + torch.arange(BLOCK_SIZE, device="cuda")).flatten()[:T]
                (a8, b8), (a4, b4) = (bench_tokens_last_case(T, HQ, HK, D, R, bits, slots, num_blocks)
                                      for bits in (8, 4))
                print(f"  {T:>8} {'decode' if decode else 'prefill':>7} | {a8:>9.4f} {b8:>9.4f} {b8 / a8:>5.2f}x | "
                      f"{a4:>9.4f} {b4:>9.4f} {b4 / a4:>5.2f}x")
        print("\ncost = tokens-last time / usual time.")
        return
    if args.banded:
        for name in args.shapes:
            HQ, HK, D, R = SHAPES[name]
            labels = [m[0] for m in MIXES if not (m[2] and (R != D or D < 2 * m[2]))]
            print(f"\n{name}  (q_heads={HQ}, kv_heads={HK}, head_dim={D}, rotary_dim={R})")
            print(f"  {'T':>6} | " + " ".join(f"{label:>9}" for label in labels) + "  (ms)  | "
                  + " ".join(f"{label:>9}" for label in labels[1:]) + "  (vs FP16)")
            for T in (int(t) for t in args.tokens.split(",")):
                ms = bench_mixed_case(T, HQ, HK, D, R)
                print(f"  {T:>6} | " + " ".join(f"{ms[label]:>9.4f}" for label in labels) + "        | "
                      + " ".join(f"{ms['FP16'] / ms[label]:>8.2f}x" for label in labels[1:]))
        print("\nRatios are FP16 append time / coded append time, same kernel. K4b32 and K4b64 are 4-bit keys "
              "with the 32 or 64 slowest-rotating elements kept at 8 bits.")
        return
    if args.coded:
        for name in args.shapes:
            HQ, HK, D, R = SHAPES[name]
            print(f"\n{name}  (q_heads={HQ}, kv_heads={HK}, head_dim={D}, rotary_dim={R})")
            print(f"  {'T':>6} | {'FP16(ms)':>9} {'8-bit(ms)':>10} {'4-bit(ms)':>10} | {'8-bit':>6} {'4-bit':>6} | "
                  f"{'torch 4-bit':>11} {'speedup':>8} | {'%peak FP16':>10} {'8-bit':>6} {'4-bit':>6}")
            for T in (int(t) for t in args.tokens.split(",")):
                ms = bench_coded_case(T, HQ, HK, D, R)
                pk = {n: 100.0 * coded_traffic(T, HQ, HK, D, R, b) / (ms[n] * 1e-3) / 1e9 / peak
                      for n, b in (("fp16", 0), ("8bit", 8), ("4bit", 4))}
                print(f"  {T:>6} | {ms['fp16']:>9.4f} {ms['8bit']:>10.4f} {ms['4bit']:>10.4f} | "
                      f"{ms['fp16'] / ms['8bit']:>5.2f}x {ms['fp16'] / ms['4bit']:>5.2f}x | "
                      f"{ms['torch_4bit']:>11.4f} {ms['torch_4bit'] / ms['4bit']:>7.2f}x | "
                      f"{pk['fp16']:>9.0f}% {pk['8bit']:>5.0f}% {pk['4bit']:>5.0f}%")
        print("\n8-bit and 4-bit columns: FP16 append time / coded append time, same kernel. torch 4-bit: "
              "rope (Triton), then quantize_kv and index_copy_ in PyTorch. %peak counts the bytes each format moves.")
        return
    for name in args.shapes:
        HQ, HK, D, R = SHAPES[name]
        print(f"\n{name}  (q_heads={HQ}, kv_heads={HK}, head_dim={D}, rotary_dim={R})")
        print(f"  {'T':>6} | {'rope(ms)':>9} {'vs torch':>9} {'%peak':>6} | "
              f"{'append(ms)':>10} {'vs torch':>9} {'vs unfused':>10} {'(max)':>7} {'%peak':>6}")
        for T in (int(t) for t in args.tokens.split(",")):
            ms, tr = bench_case(T, HQ, HK, D, R), traffic(T, HQ, HK, D, R)

            def pct(nbytes: int, t_ms: float) -> float:
                return 100.0 * nbytes / (t_ms * 1e-3) / 1e9 / peak

            print(f"  {T:>6} | {ms['rope']:>9.4f} {ms['rope_torch'] / ms['rope']:>8.2f}x "
                  f"{pct(tr.rope_bytes, ms['rope']):>5.0f}% | "
                  f"{ms['fused']:>10.4f} {ms['torch_append'] / ms['fused']:>8.2f}x "
                  f"{ms['unfused'] / ms['fused']:>9.2f}x {tr.unfused_bytes / tr.fused_bytes:>6.2f}x "
                  f"{pct(tr.fused_bytes, ms['fused']):>5.0f}%")
    print("\n(max) = traffic ratio, the most that fusion can gain from bandwidth alone. Gains above "
          "it at small T come from fixed per-call costs: one launch and one output allocation fewer.")


if __name__ == "__main__":
    main()
