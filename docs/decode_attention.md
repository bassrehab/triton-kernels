# Decode Attention over a Paged KV Cache in Triton

## Overview

During decoding each sequence has one new query, and it attends over everything cached so
far. Almost all of the work is reading K and V, so at long context this is the
memory-bound step of a decode layer.

`decode_attention` reads the same paged cache that `rope_kv_append` writes, and handles
grouped-query attention without expanding the cache. On an A100, with 8 sequences and 32k
or more tokens of context, it moves data at 78-90% of the card's theoretical peak
bandwidth, which is as fast as a plain memory copy. It is 1.1-3.8x faster than the best
PyTorch formulation, and within 14% of FlashAttention's CUDA kernel on GQA shapes, while
reading a paged cache that FlashAttention cannot read directly.

```python
import torch
from triton_kernels import decode_attention

B, D, block_size = 4, 128, 16
q = torch.randn(B, 32, D, device="cuda", dtype=torch.float16)            # one query per sequence
k_cache = torch.randn(4096, block_size, 8, D, device="cuda", dtype=torch.float16)
v_cache = torch.randn_like(k_cache)                                      # (blocks, block_size, kv_heads, D)
block_table = torch.randperm(4096, device="cuda")[: B * 64].view(B, 64)  # physical block per logical block
seq_lens = torch.tensor([1000, 37, 512, 1024], device="cuda")

out = decode_attention(q, k_cache, v_cache, block_table, seq_lens, max_seq_len=1024)   # (B, 32, D)
```

Token `t` of sequence `b` lives in physical block `block_table[b, t // block_size]` at offset
`t % block_size`, the layout vLLM uses. A contiguous cache is the same thing with consecutive
block ids. Query head `h` reads KV head `h // (q_heads // kv_heads)`.

## How it works

A single query row cannot fill a GPU, so the context is split. Each program attends one
group of query heads over one chunk of the cache and keeps a partial softmax: a running
maximum, a running sum, and the weighted sum of V. A second, small kernel merges the
partials. This is the "flash-decoding" scheme.

### Design decisions

1. **Query heads that share a KV head run together.** With GQA, the 4 or 8 query heads of
   one KV head are one tile, so K and V are read once per KV head. Expanding the cache to
   one head per query head, which `scaled_dot_product_attention` needs, multiplies the
   traffic by the group size.
2. **Each cached token is one contiguous row.** The gather through the block table selects
   rows, and each row of `D` elements still loads with 128-bit instructions.
3. **Three or more pipeline stages.** The K and V addresses come from the block table. With
   two stages, Triton 3.0 cannot pipeline those loads: it prints "operation scheduled before
   its operands" and compiles the loop unpipelined, which measured 15-40% slower.
4. **A finite stand-in for minus infinity.** Merging two empty partials with real
   infinities computes `inf - inf`. A large finite value makes an empty split a no-op.
5. **Bad input is skipped on the GPU, not checked on the host.** A length beyond the block
   table is clamped, and a block id outside the cache is ignored. A host check would force
   a device sync on every decode step.
6. **The tuning key includes the split count and the row count.** The best tile size
   depends on how long each program's chunk is and how many programs run at once. Tuned per
   context length only, a config chosen at one batch size ran up to 16% slow at another.

### Split rule

More splits fill the GPU, but each one costs a fixed start-up and a partial to merge.

```
splits = min(16, ceil(1024 / rows), ceil(context / 256))      rows = sequences * kv_heads
```

This was fitted to a sweep on A100. Across 24 points (1 and 8 sequences, 8 and 32 KV heads,
2k-131k tokens) it is within 9.2% of the best split count everywhere, and within 3% at 19
of them. Pass `num_splits` to override it.

## Benchmark results

A100-SXM4-80GB, FP16, Triton 3.0.0, block size 16, pages scattered across the cache.
Every baseline gets the cache in the form it is best at:

- **torch matmul**: GQA-aware matmul + softmax on a pre-gathered, contiguous cache. It
  reads K and V once, like the kernel. The strongest PyTorch baseline.
- **torch SDPA**: `scaled_dot_product_attention` on a contiguous cache already expanded to
  one head per query head.
- **torch paged**: gathers the pages, then runs the matmul baseline. This is what PyTorch
  costs per decode step on a paged cache.
- **FlashAttention**: `flash_attn_func` 2.8.3 (CUDA) on a pre-gathered, contiguous cache.

Speedups are baseline time divided by kernel time.

llama3-8b (32 query heads, 8 KV heads):

| Sequences | Context | Kernel | vs matmul | vs SDPA | vs paged | vs FlashAttention | % of peak bandwidth |
|---|---|---|---|---|---|---|---|
| 1 | 2,048 | 0.028 ms | 1.53x | 1.68x | 3.8x | 0.97x | 15% |
| 1 | 32,768 | 0.133 ms | 2.18x | 2.70x | 8.4x | 0.86x | 50% |
| 1 | 131,072 | 0.393 ms | 2.72x | 3.36x | 10.9x | 0.87x | 67% |
| 8 | 2,048 | 0.075 ms | 1.34x | 3.15x | 7.1x | 0.97x | 44% |
| 8 | 32,768 | 0.667 ms | 2.26x | 4.95x | 12.1x | 0.95x | 79% |
| 8 | 131,072 | 2.421 ms | 2.49x | n/a | 13.3x | 1.00x | 87% |

At 131,072 tokens, across shapes:

| Shape (Q / KV heads) | Sequences | Kernel | vs matmul | vs paged | vs FlashAttention | % of peak bandwidth |
|---|---|---|---|---|---|---|
| llama3-8b (32 / 8) | 1 | 0.393 ms | 2.72x | 10.9x | 0.87x | 67% |
| llama3-70b (64 / 8) | 1 | 0.387 ms | 3.80x | 12.1x | 0.90x | 68% |
| llama2-7b (32 / 32) | 1 | 1.284 ms | 1.12x | 10.8x | 0.96x | 82% |
| llama3-8b (32 / 8) | 8 | 2.421 ms | 2.49x | 13.3x | 1.00x | 87% |
| llama3-70b (64 / 8) | 8 | 2.424 ms | 3.80x | 14.6x | 1.00x | 87% |
| llama2-7b (32 / 32) | 8 | 9.380 ms | 1.16x | 12.0x | 1.47x | 90% |

Across all 24 points:

- **vs torch matmul**: 1.10-3.80x. The gain grows with the GQA ratio and the context.
- **vs torch SDPA**: 0.95-8.1x. Without GQA it is at parity; with GQA, SDPA pays for the
  expanded cache. SDPA is "n/a" where that expanded cache exceeded the benchmark's 12 GB budget.
- **vs torch paged**: 3.8-14.6x.
- **vs FlashAttention**: 0.86-1.02x on the GQA shapes, so FlashAttention is up to 14% faster
  there. Without GQA the kernel is 0.93-0.97x at one sequence and 1.28-1.47x at eight.

Two passes agree within 0.7% at every point. Scattered pages cost nothing measurable:
against sequential pages the kernel ran between 4% faster and 6% slower.

## Roofline analysis

![Decode attention roofline, batch 8](figures/decode_attention_roofline.png)

Per KV head with G query heads over L cached tokens of head dim D, the work is `4 G L D`
FLOPs against `4 L D` bytes of FP16 K and V. Arithmetic intensity is G FLOPs/byte: 4 for
llama3-8b, against an A100 ridge point of about 153. It is memory-bound at every shape.

**How close to the ceiling.** A plain 1 GB copy on this card reaches 1757 GB/s, 86% of the
2039 GB/s theoretical peak. With eight sequences the kernel reaches 78-88% of peak at
32,768 tokens and 87-90% at 131,072. That is 90-104% of the plain-copy rate; it can pass
100% because a copy also writes, and this kernel almost only reads.

**One sequence is partly launch-bound.** At 2,048 tokens the K and V bytes would take about
5 microseconds to move, but the call takes 28: two kernel launches dominate. At 131,072
tokens one sequence reaches 67-68% of peak on the GQA shapes and 82% without GQA.

![Decode attention roofline, batch 1](figures/decode_attention_roofline_batch1.png)

## Correctness

`tests/test_decode_attention.py` checks the kernel against a PyTorch reference that uses
one softmax over the whole context, with no splitting and with KV heads expanded. It covers
GQA and MQA, head dims and block sizes that are not powers of two, mixed and empty
sequences, scattered pages, bad block ids, every autotune config, BF16, a 100,000-token
context, and a cache past 2^31 elements. All 20 tests pass on A100; 17 of them also run
without a GPU.

```bash
pytest tests/test_decode_attention.py -v                      # GPU
TRITON_INTERPRET=1 pytest tests/test_decode_attention.py -v   # no GPU (Linux)
```

The BF16 test needs a GPU: Triton's CPU interpreter multiplies BF16 values as raw integers
in `tl.dot`.

## Reproducing results

```bash
python benchmarks/bench_decode_attention.py
python benchmarks/bench_decode_attention.py --sweep-splits
python benchmarks/roofline/decode_attention_roofline.py --batch 8 \
    --output docs/figures/decode_attention_roofline.png
```

The FlashAttention column needs `pip install flash-attn`; without it the column reads "n/a".

## Limitations and future work

- **FP16 and BF16 caches only.** Reading a 4-bit or FP8 cache with in-kernel dequantization
  is the next stage; it would cut the bytes that bound this kernel by 4x or 2x.
- **Tuned on A100 only.** The split rule and the config list come from one card.
- **AMD MI300X and H100**: the kernels compile for both, but have not run on either.
- **vLLM**: no comparison yet with its paged-attention kernel.
- **Multiple GPUs**: not tested with tensors on a GPU other than the current device.
- **`max_seq_len`**: without it the call reads `seq_lens.max()`, which forces a device sync.
