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

The cache can also be stored as 8-bit or 4-bit codes, which is 1.9x or 3.8x less memory.
The kernel reads the codes directly, on integer tensor cores. With 8 sequences and 32k or
more tokens a 4-bit cache is 1.33-1.47x faster than FP16 on Triton 3.9.0 (1.12-1.32x on
Triton 3.0.0); with one sequence it is about level on GQA shapes. It stays well short of
its own bandwidth bound: see [Quantized KV cache](#quantized-kv-cache-8-bit-and-4-bit).

**4 bits is safe for V, not for K.** On the two models measured, 8-bit K with 4-bit V moves
perplexity by 1-2%. 4-bit K costs 8% on one model and breaks the other. See
[Accuracy on a model](#accuracy-on-a-model) before choosing a format.

Everything here was measured on two software stacks, and each number says which:
Triton 3.0.0 with PyTorch 2.4.1, and Triton 3.9.0 with PyTorch 2.16.0, which is what
`pip install torch` gave in December 2026. See [Triton versions](#triton-versions).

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

### Triton versions

The tables above are from Triton 3.0.0 with PyTorch 2.4.1. On Triton 3.9.0 with PyTorch
2.16.0, same card:

- **Long contexts are unchanged.** At 32,768 tokens and above the kernel takes 0.95-1.01x
  of its Triton 3.0.0 time, and reaches the same 79-88% and 86-90% of peak bandwidth.
- **Launch-bound calls are slower.** With one sequence and 2,048 tokens a call takes 60-67
  microseconds, against 28-50 on Triton 3.0.0.
- **Against PyTorch**: 1.10-3.75x over torch matmul, as before. PyTorch's own paged path
  got faster, so that ratio is 3.0-7.9x, down from 3.8-14.6x.
- FlashAttention was not rebuilt for PyTorch 2.16.0, so that column was not remeasured.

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

## Quantized KV cache (8-bit and 4-bit)

```python
from triton_kernels import decode_attention, quantize_kv

k_codes, k_qparams = quantize_kv(k_cache, bits=8)     # int8  (blocks, block_size, kv_heads, D)
v_codes, v_qparams = quantize_kv(v_cache, bits=4)     # uint8 (blocks, block_size, kv_heads, D // 2)
                                                      # qparams: (blocks, block_size, kv_heads, 2)
out = decode_attention(q, k_codes, v_codes, block_table, seq_lens, max_seq_len=1024,
                       k_qparams=k_qparams, v_qparams=v_qparams)
```

### Format

Each cached token of each KV head, one row of `D` values, gets its own range:
`value = step * code + zero`. The step and zero are stored in FP16 next to the codes.

| Format | Codes | Bytes per row of D = 128 | K + V memory vs FP16 |
|---|---|---|---|
| FP16 | none | 256 | 1x |
| 8-bit | int8, -128 to 127 | 128 + 4 | 1.94x less |
| 4-bit | 0 to 15, two per byte, element 2i in the low nibble | 64 + 4 | 3.76x less |

K and V can use different formats, and either can stay in FP16.

The 8-bit format is linear integer codes, not FP8. The kernel cannot read an FP8 cache, and
nothing here is a comparison with one. Triton does not compile the FP8 E4M3 type for A100.

### Accuracy on a model

Teacher-forced perplexity on the WikiText-2 test set, in 1,024-token windows with the
second half of each window scored (30,720 scored tokens). Every attention layer reads K and
V after a round trip through the format, with K quantized after the rotary embedding, as
`rope_kv_append` stores it. The round trip is the PyTorch reference of the format
(`quantize_kv_reference`, `dequantize_kv_reference`) inside a Hugging Face model in FP32 on
a laptop. The Triton kernel is not in this loop; the tests bound its own error separately.

| K / V format | SmolLM2-135M (9 / 3 heads, D = 64) | Qwen2.5-1.5B (12 / 2 heads, D = 128) | K + V memory at D = 128 |
|---|---|---|---|
| FP | perplexity 14.01 | perplexity 8.43 | 1x |
| 8-bit / 8-bit | 1.001x | 1.008x | 1.94x less |
| FP / 4-bit | 1.006x | 1.009x | |
| 8-bit / 4-bit | 1.006x | 1.018x | 2.56x less |
| 4-bit / FP | 1.075x | 2,700x (broken) | |
| 4-bit / 4-bit | 1.082x | 2,600x (broken) | 3.76x less |

- **Use 8-bit K with 4-bit V.** It is within 2% of FP perplexity on both models, takes 2.56x
  less memory than FP16, and on llama3-8b shapes with 8 sequences and 32,768 tokens runs
  1.17x faster than FP16 (A100, Triton 3.9.0).
- **4-bit V is cheap.** About 1% on both models.
- **4-bit K is not safe with one range per token.** SmolLM2-135M loses 8%. Qwen2.5-1.5B
  stops working: its next token agrees with the FP model 0.4% of the time.
- **One layer breaks Qwen2.5-1.5B.** Its first layer's keys have a norm near 740, against
  16-20 in the middle and last layers, so the same relative error is a far larger absolute
  error in the attention scores. With 4-bit K in any one other layer, perplexity moves by
  about 3% at most (one window). With the first layer's K at 8 bits and the rest at 4,
  perplexity is 1.20x; with the first two layers at 8 bits, 1.12x (10,240 scored tokens).
  Each layer has its own cache tensors, so mixing formats by layer needs no kernel change,
  but it does not recover all of the loss.

The speedups quoted for "a 4-bit cache" on this page are for K and V both at 4 bits. They
measure the kernel, not a configuration to deploy as it is.

**Longer context does not change it.** Qwen2.5-1.5B in 4,096-token windows (24,576 scored
tokens): 8-bit / 8-bit 1.008x, 8-bit / 4-bit 1.017x, and 4-bit K broken as before.

This is two small models and one metric. Nothing here says how a Llama-3-class model
behaves.

### How it works

1. **The scale and offset leave the inner loop.** With one step and one zero per token,
   `q . k_t = step_t * (q . code_t) + zero_t * sum(q)`. Dequantizing costs one multiply-add
   per score, not one per element, and the matrix product runs on the raw codes. V works
   the same way: the codes meet `p_t * step_t`, and the zeros add one running sum per query row.
2. **Codes stay integers.** A100 tensor cores multiply signed 8-bit integers. The query, and
   later the attention weights, are rounded to 15 bits and split into two 7-bit digits, so
   each product is two integer products. An 8-bit K tile then goes from global memory to
   shared memory to the tensor cores without entering a register. Converting codes to FP16
   first was the obvious design and was measured: 0.75x of FP16 speed for 8-bit and 1.01x
   for 4-bit, against 1.11x for both with integer products on the same point.
3. **4-bit codes are unpacked with masks, not shifts.** The low nibble is `byte & 0x0F`.
   The high nibble stays where it is: `(byte ^ 0x80) & 0xF0` read as a signed byte is
   `16 * (code - 8)`, and the 16 and the 8 are undone on the scores. In the A100 code
   Triton 3.0 generates, the masked product takes 118 instructions per thread per tile and
   the shifted one 286; the FP16 product takes 116.
4. **Rounding is relative and centred.** The weights are rounded against the largest one in
   the tile, per query row, so a tile of small weights keeps its precision. Codes are centred
   before they meet the rounded weights, so the rounding error averages out. A test with FP32
   queries bounds the kernel's own error at 1e-3 on outputs of order 1, the same size as the
   rounding of an FP16 output.

### Results

A100-SXM4-80GB, block size 16, scattered pages. Same kernel, same data, three cache
formats. Speedup is FP16 time divided by coded time. The Triton version matters here, so
both are given; the times are from Triton 3.9.0 with PyTorch 2.16.0.

llama3-8b (32 query heads, 8 KV heads):

| Sequences | Context | FP16 | 8-bit | 4-bit | 8-bit speedup | 4-bit speedup | 4-bit on Triton 3.0.0 |
|---|---|---|---|---|---|---|---|
| 1 | 8,192 | 0.070 ms | 0.074 ms | 0.076 ms | 0.94x | 0.92x | 1.08x |
| 1 | 32,768 | 0.126 ms | 0.127 ms | 0.120 ms | 0.99x | 1.05x | 1.10x |
| 1 | 131,072 | 0.388 ms | 0.418 ms | 0.383 ms | 0.93x | 1.01x | 1.02x |
| 8 | 8,192 | 0.209 ms | 0.200 ms | 0.159 ms | 1.05x | 1.31x | 1.19x |
| 8 | 32,768 | 0.661 ms | 0.569 ms | 0.456 ms | 1.16x | 1.45x | 1.30x |
| 8 | 131,072 | 2.417 ms | 2.056 ms | 1.646 ms | 1.18x | 1.47x | 1.32x |

At 131,072 tokens, across shapes, on Triton 3.9.0:

| Shape (Q / KV heads) | Sequences | 8-bit speedup | 4-bit speedup | 4-bit, % of plain-copy bandwidth | 4-bit on Triton 3.0.0 |
|---|---|---|---|---|---|
| llama3-8b (32 / 8) | 1 | 0.93x | 1.01x | 21% | 1.02x |
| llama3-70b (64 / 8) | 1 | 0.94x | 1.02x | 21% | 1.01x |
| llama2-7b (32 / 32) | 1 | 1.05x | 1.33x | 34% | 1.02x |
| llama3-8b (32 / 8) | 8 | 1.18x | 1.47x | 39% | 1.32x |
| llama3-70b (64 / 8) | 8 | 1.18x | 1.47x | 39% | 1.32x |
| llama2-7b (32 / 32) | 8 | 1.03x | 1.34x | 37% | 1.12x |

Across all 24 points:

| | Triton 3.9.0 | Triton 3.0.0 |
|---|---|---|
| 4-bit, 8 sequences, 32,768+ tokens | 1.33-1.47x | 1.12-1.32x |
| 4-bit, 1 sequence, 32,768+ tokens | 1.01-1.05x on GQA shapes, 1.27-1.33x on llama2-7b | 0.97-1.10x |
| 8-bit, 8 sequences, 32,768+ tokens | 1.03-1.18x | 1.01-1.10x |
| 8-bit, 1 sequence, 32,768+ tokens | 0.93-1.05x | 0.88-1.00x |
| 4-bit, all 24 points | 0.88-1.47x | 0.84-1.32x |
| 8-bit, all 24 points | 0.92-1.18x | 0.74-1.10x |

- At 2,048 tokens with one sequence the call is launch-bound, and a coded cache is level
  or slower on both versions (0.88-0.95x on Triton 3.9.0).
- **Against FlashAttention** reading the same values in FP16, the 4-bit kernel with eight
  sequences is 1.14-1.47x on the GQA shapes on Triton 3.9.0 and 1.02-1.32x on Triton 3.0.0.
  That comparison used PyTorch 2.4.1 on both.

Two passes agree within 0.4% at 32,768 tokens and above on Triton 3.9.0, and within 2% on
Triton 3.0.0. The split rule was re-swept for coded caches on Triton 3.0.0 and was not
changed; it is within 9% of the best count from 8,192 tokens up.

### Why it is not 4x faster

![Decode attention by cache format](figures/decode_attention_formats.png)

A 4-bit cache has a quarter of the bytes, so its bandwidth bound is close to 4x the FP16
one. With eight sequences and 32,768 or more tokens the kernel reaches 36-39% of
plain-copy bandwidth on those bytes on Triton 3.9.0 (31-35% on Triton 3.0.0), where FP16
reaches 91-104%. A coded cache is bound by instructions per element, not by bandwidth. The
figure is from Triton 3.0.0.

The time goes to V, not to K. At llama3-8b, eight sequences, 32,768 tokens, on Triton 3.0.0:

| K | V | Time | % of plain-copy bandwidth |
|---|---|---|---|
| FP16 | FP16 | 0.670 ms | 92% |
| 8-bit | FP16 | 0.550 ms | 84% |
| FP16 | 8-bit | 0.641 ms | 72% |

Both mixed rows read the same number of bytes. The product for V contracts over tokens, so
it reads the V tile down its columns, and a tile is stored by rows. FP16 has a transposing
16-bit load for that. Bytes do not: Triton fetches them from shared memory one at a time,
64 single-byte loads per thread per tile. Removing the weight-rounding arithmetic changed the
time by 1%, and removing the second digit product did not change it, so the gather is the
cost.

That analysis is of the code Triton 3.0.0 generates. Triton 3.9.0 was not taken apart the
same way, but the asymmetry is still there: 0.57 ms with K in 8 bits and V in FP16, 0.81 ms
the other way round.

Storing V with tokens last inside each block makes those columns contiguous. Two prototypes
of that were slower in Triton 3.0 (the better one took 0.77 ms against 0.61 ms for 8-bit),
and its 4-bit form crashed the compiler at tiles of 128 tokens or more, so the cache keeps
one layout.

## Correctness

`tests/test_decode_attention.py` checks the kernel against a PyTorch reference that uses
one softmax over the whole context, with no splitting and with KV heads expanded. It covers
GQA and MQA, head dims and block sizes that are not powers of two, mixed and empty
sequences, scattered pages, bad block ids, every autotune config, BF16, a 100,000-token
context, and a cache past 2^31 elements.

Coded caches are checked against attention over the dequantized values, so those tests
measure the kernel and not the quantizer. They cover every pairing of FP16, 8-bit and 4-bit
for K and V, tokens with their own offsets and ranges from 1e-3 to 3, head dims of 16 and
32, BF16 queries, and a sequence whose every block id is invalid.

All 73 tests pass on A100, on Triton 3.0.0 with PyTorch 2.4.1 and on Triton 3.9.0 with
PyTorch 2.4.1 and 2.16.0. 66 of them also run without a GPU. A 74th checks that the Hub
copy of the kernel matches the source.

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
python benchmarks/bench_decode_attention.py --compare-formats      # FP16 vs 8-bit vs 4-bit
python benchmarks/bench_decode_attention.py --kv-bits 4            # 4-bit against the baselines
python benchmarks/roofline/decode_attention_roofline.py --batch 8 \
    --output docs/figures/decode_attention_roofline.png
python benchmarks/roofline/decode_attention_roofline.py --formats --batch 8 \
    --output docs/figures/decode_attention_formats.png
```

The FlashAttention column needs `pip install flash-attn`; without it the column reads "n/a".

## Limitations and future work

- **Coded caches are instruction-bound.** A 4-bit cache runs at about a third of its
  bandwidth bound. The gap is the byte gather for V described above.
- **No FP8.** The 8-bit format is linear integer codes.
- **4-bit K loses accuracy.** One range per token is too coarse for keys: see
  [Accuracy on a model](#accuracy-on-a-model). A finer range (per group of elements, or a
  fixed scale per element folded into the query) is not built.
- **Accuracy is measured on two small models only**, by emulating the format in PyTorch at
  contexts of 1,024 and 4,096 tokens. No Llama-3-class model, no context past 4,096 tokens,
  no task metric.
- **Writing a coded cache**: `rope_kv_append` writes this format directly, bit for bit
  what `quantize_kv` gives on an FP16 cache. See [rope.md](rope.md#writing-a-quantized-cache).
- **Tuning noise with one sequence.** In one run the autotuner picked a config that took
  0.56 ms on a 4-bit point the benchmark measured at 0.39 ms.
- **Tuned on A100 and Triton 3.0.0 only.** The split rule and the config list come from
  one card and one compiler version.
- **AMD MI300X and H100**: the kernels compile for both, but have not run on either.
- **vLLM**: no comparison yet with its paged-attention kernel.
- **Multiple GPUs**: not tested with tensors on a GPU other than the current device.
- **`max_seq_len`**: without it the call reads `seq_lens.max()`, which forces a device sync.
