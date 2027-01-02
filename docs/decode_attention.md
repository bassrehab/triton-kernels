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

**On Triton 3.3 or later, store coded V with tokens last.** It is an option
(`v_tokens_last=True`) and off by default. With 8-bit K and 4-bit V, 8 sequences and 32k or
more tokens, it takes the speedup over FP16 from 1.19-1.32x to 1.50-1.62x, which is faster
than plain 4-bit K and V in the usual layout. See
[V with tokens last](#v-with-tokens-last).

**4 bits is safe for V, not for plain K.** On the three models measured, 8-bit K with 4-bit
V moves perplexity by 1-2%. Plain 4-bit K costs 4-8% on two of them and breaks the third.
A banded 4-bit K, which keeps its 32 or 64 slowest-rotating elements at 8 bits, does not:
with a band of 64 it is level with 8-bit K, in 3.0x less memory than FP16 against 2.6x. See
[Accuracy on a model](#accuracy-on-a-model) before choosing a format.

**In a model the gain is capacity.** With both kernels inside Llama-3.1-8B, a Python
decode loop takes about 27 ms a token whatever the cache holds, so at equal batch the
format rarely shows. At equal memory it does: 56 GiB of cache at 32,768 tokens holds 14
sequences in FP16 and 35 as 8-bit K with 4-bit V, which decode 1.58x the tokens per
second at 0.3-0.7% of perplexity, or 1.90x with V stored tokens last. See
[In a model](#in-a-model). vLLM and SGLang decode the FP16 cache at the same speed as this
loop, so that baseline is a fair one: 1.86x over vLLM and 1.84x over SGLang. See
[Against serving engines](#against-serving-engines).

**It is not the fastest kernel on every GPU.** FlashInfer is faster in FP16 and on short
single-sequence calls, and FOSCAR is 1.7-2.1x faster on H100. See
[Against FlashInfer and FOSCAR](#against-flashinfer-and-foscar).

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

# Smaller: 4-bit keys that keep their 32 slowest-rotating elements at 8 bits.
k_codes, k_qparams = quantize_kv(k_cache, bits=4, band=32)    # int8 (..., 32 + (D - 32) // 2), qparams (..., 4)
out = decode_attention(q, k_codes, v_codes, block_table, seq_lens, max_seq_len=1024,
                       k_qparams=k_qparams, v_qparams=v_qparams)
```

Which to use: 8-bit K with 4-bit V is the fastest safe choice, with V
[stored tokens last](#v-with-tokens-last) on Triton 3.3 or later. A banded 4-bit K is 14-22%
smaller and somewhat slower. Plain 4-bit K is the fastest and smallest, and loses accuracy;
see [Accuracy on a model](#accuracy-on-a-model).

### Format

Each cached token of each KV head, one row of `D` values, gets its own range:
`value = step * code + zero`. The step and zero are stored in FP16 next to the codes.

| Format | Codes | Bytes per row of D = 128 |
|---|---|---|
| FP16 | none | 256 |
| 8-bit | int8, -128 to 127 | 128 + 4 |
| 4-bit | 0 to 15, two per byte, element 2i in the low nibble | 64 + 4 |
| 4-bit with a band of 64 (K only) | 64 elements as 8-bit codes, then the other 64 as 4-bit codes | 64 + 32 + 8 |
| 4-bit with a band of 32 (K only) | 32 elements as 8-bit codes, then the other 96 as 4-bit codes | 32 + 48 + 8 |

K and V can use different formats, and either can stay in FP16.

**The band.** A banded K row keeps the 32 or 64 elements that the rotary embedding turns
most slowly (the last 16 or 32 rotary pairs) at 8 bits, with a step and zero of their own.
The other elements are 4-bit codes with a second step and zero, so a banded row has four
qparams. The band's codes come first in the row, in ascending element order.
`quantize_kv(k, bits=4, band=32)` writes it, and `decode_attention` recognises it by its
width. Both take `interleaved`, the pairing convention of the rotary embedding, because
that decides which elements are the slow ones. The head dim must be at least twice the band.

The 8-bit format is linear integer codes, not FP8. The kernel cannot read an FP8 cache, and
nothing here is a comparison with one. Triton does not compile the FP8 E4M3 type for A100.

### Accuracy on a model

Teacher-forced perplexity on the WikiText-2 test set, in 1,024-token windows with the
second half of each window scored. Every attention layer reads K and V after a round trip
through the format, with K quantized after the rotary embedding, as `rope_kv_append` stores
it. The round trip is the PyTorch reference of the format (`quantize_kv_reference`,
`dequantize_kv_reference`) inside a Hugging Face model on a laptop. The Triton kernel is
not in this loop. [In a model](#in-a-model) repeats the measurement with both kernels in
the loop, on an A100, and lands within 0.3 points of every figure here.

Perplexity relative to the same model in floating point:

| K format | V format | SmolLM2-135M (D = 64) | Qwen2.5-1.5B (D = 128) | Llama-3.1-8B (D = 128) | K + V memory at D = 128 |
|---|---|---|---|---|---|
| 8-bit | 8-bit | 1.001x | 1.008x | 1.000x | 1.94x less |
| 8-bit | 4-bit | 1.006x | 1.018x | 1.007x | 2.56x less |
| 4-bit, band of 64 | 4-bit | head dim too small | 1.012x | 1.009x | 2.98x less |
| 4-bit, band of 32 | 4-bit | 1.009x | 1.018x | 1.027x | 3.28x less |
| 4-bit | 4-bit | 1.082x | 2,600x (broken) | 1.043x | 3.76x less |

Scored tokens: 30,720 for the first two models (FP32), 15,360 for Llama-3.1-8B (FP16).
Floating-point perplexities are 14.01, 8.43 and 5.45.

- **4-bit V is cheap.** With K in floating point it costs 0.6-0.9% on the two small models.
- **Plain 4-bit K is not safe.** It costs 4-8% where it works, and Qwen2.5-1.5B stops
  working: its next token agrees with the floating-point model 0.4% of the time.
- **A band of 32 fixes that.** No model breaks, and the two small ones are level with
  8-bit K. Llama-3.1-8B recovers about 40% of what plain 4-bit K loses.
- **A band of 64 is level with 8-bit K** on both models it fits, in 14% less memory than
  8-bit K with 4-bit V.

**Why keys need it.** Most of a key is the same for every token. Before the rotary
embedding, 51-100% of the keys' energy in every layer of all three models is in their
mean over tokens. With one range per row, that fixed part sets the step, and the part that
differs between tokens, which is what attention reads, falls between two 4-bit codes. In
Qwen2.5-1.5B's first layer the fixed part is everything (keys of norm 780, against about
20 in most later layers) and it sits in the 8 slowest rotary pairs, where it survives the
rotation as a near-constant. Quantizing that layer's keys to plain 4 bits scrambles its
attention; with 4-bit K in any one other layer, perplexity moves by about 3% at most.

A band takes those elements out of the 4-bit range. On Llama-3.1-8B the fixed part is
spread over many pairs, so a band of 32 helps less, and a band of 64 works mostly by
giving half the row 8 bits.

**What else was tried**, on 5,000-10,000 scored tokens per model:

| K scheme (V at 4 bits) | SmolLM2-135M | Qwen2.5-1.5B | Llama-3.1-8B | Why not |
|---|---|---|---|---|
| One range per group of 32 elements | 1.038x | 280x | not run | does not fix the first layer |
| A fixed rotation of the key (Hadamard) | 1.034x | 930x | 1.028x | spreads the fixed part, does not remove it |
| Subtract the mean key, then rotate | 1.033x | 1.022x | 1.028x | needs calibration per model, and a correction per token on every read |
| Band of 16 elements | 1.036x | 2.8x | 1.038x | too narrow |

**Longer context does not change the picture.** Qwen2.5-1.5B in 4,096-token windows
(24,576 scored tokens): 8-bit K and V 1.008x, 8-bit K with 4-bit V 1.017x, and plain 4-bit
K broken as before. With the kernels in the loop it holds to 32,768 tokens, banded
formats included: see [In a model](#in-a-model).

The speedups quoted for "a 4-bit cache" on this page are for K and V both in plain 4 bits.
They measure the kernel, not a configuration to deploy.

This is three models and one metric.

### How it works

1. **The scale and offset leave the inner loop.** With one step and one zero per token,
   `q . k_t = step_t * (q . code_t) + zero_t * sum(q)`. Dequantizing costs one multiply-add
   per score, not one per element, and the matrix product runs on the raw codes. V works
   the same way: the codes meet `p_t * step_t`, and the zeros add one running sum per query row.
   This is not new here: FOSCAR ([arXiv 2611.09722](https://arxiv.org/abs/2611.09722),
   November 2026) published it as *affine folding*. See [Related work](#related-work).
2. **Codes stay integers.** A100 tensor cores multiply signed 8-bit integers. The query, and
   later the attention weights, are rounded to 15 bits and split into two 7-bit digits, so
   each product is two integer products. On the A100 an 8-bit K tile is copied from global to
   shared memory without going through registers (`cp.async`). The matrix instruction
   (`mma.sync`) takes its inputs from registers, so the codes are then loaded from shared
   memory into registers. What they skip is the conversion to FP16. Converting codes to FP16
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
5. **A band is one more narrow product.** The band's bytes are 8-bit codes at the start of
   the row, so like an 8-bit K tile they need no unpacking or conversion, and they add
   `band_step_t * (q_band . code_t) + band_zero_t * sum(q_band)` to the score. Which query
   elements meet the band is index arithmetic on the pairing convention, done once per
   program. The 4-bit part gets a tile of its own width, and the four qparams of a row
   come in one load; together those were worth 6-19% on GQA shapes.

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

### K and V in different formats

Same card, Triton 3.9.0 with PyTorch 2.16.0. V is 4-bit except in the first column. Speedup
is FP16 time divided by coded time.

| Shape (Q / KV heads) | Sequences | Context | K 8-bit, V 8-bit | K 8-bit | K 4-bit, band 64 | K 4-bit, band 32 | K 4-bit |
|---|---|---|---|---|---|---|---|
| llama3-8b (32 / 8) | 8 | 32,768 | 1.16x | 1.32x | 1.25x | 1.23x | 1.45x |
| llama3-8b (32 / 8) | 8 | 131,072 | 1.18x | 1.31x | 1.26x | 1.22x | 1.47x |
| llama3-70b (64 / 8) | 8 | 131,072 | 1.18x | 1.30x | 1.26x | 1.22x | 1.46x |
| llama2-7b (32 / 32) | 8 | 131,072 | 1.03x | 1.19x | 1.13x | 1.11x | 1.33x |
| llama3-8b (32 / 8) | 1 | 131,072 | 0.93x | 1.03x | 0.88x | 0.81x | 1.01x |
| llama2-7b (32 / 32) | 1 | 131,072 | 1.05x | 1.09x | 1.12x | 1.11x | 1.33x |
| K + V memory vs FP16 | | | 1.94x less | 2.56x less | 2.98x less | 3.28x less | 3.76x less |
| Perplexity vs floating point | | | 1.000-1.008x | 1.006-1.018x | 1.009-1.012x | 1.009-1.027x | 1.043x to broken |

- **8-bit K with 4-bit V is the fastest safe format**: 1.19-1.32x with 8 sequences at
  32,768 tokens and above, 1.03-1.09x with one.
- **A banded K is 4-8% slower than that with 8 sequences** (1.11-1.26x of FP16), and
  14-22% smaller.
- **With one sequence on GQA shapes a banded K is slower than FP16**, 0.81-0.93x at 32,768
  tokens and above. There each program is bound by its own instruction stream, and a banded
  row is three products where an 8-bit row is one.
- Without GQA (llama2-7b) a banded K with one sequence is 1.09-1.12x.
- At 2,048 tokens with one sequence the call is launch-bound and every coded format is
  slower than FP16, 0.78-0.99x.
- **On Triton 3.0.0 a banded K is not faster than FP16.** With 8 sequences at 32,768 tokens
  and above it is 0.97-1.02x with a band of 64 and 0.85-0.93x with a band of 32, where
  8-bit K is 1.06-1.19x.

Two passes on Triton 3.9.0 agree within 3% at 32,768 tokens and above, except one FP16
point where the autotuner picked a config 26% slower in one pass. The plain formats are
unchanged by this work: FP16, 8-bit and 4-bit take 0.663, 0.570 and 0.456 ms at llama3-8b
with 8 sequences and 32,768 tokens, against 0.661, 0.569 and 0.456 before.

### V with tokens last

```python
v_last = v_codes.permute(0, 2, 3, 1).contiguous()     # (blocks, kv_heads, bytes, block_size)
out = decode_attention(q, k_codes, v_last, block_table, seq_lens, max_seq_len=1024,
                       k_qparams=k_qparams, v_qparams=v_qparams, v_tokens_last=True)
```

The same codes in another order: inside each block, the bytes of one element for
consecutive tokens sit next to each other. The product for V contracts over tokens, so
this is the order the tensor cores want: the bytes are loaded from shared memory into
registers with wide loads, without the single-byte loads described
[below](#why-it-is-not-4x-faster). Memory, step and zero, and accuracy do not change.
`rope_kv_append(..., v_tokens_last=True)` writes this layout directly.

Ordering V for the product that reads it is not new either. FOSCAR's Hopper kernel packs V
according to the transposed V tile, for the same reason (its Appendix A.1). What this page adds
is what the order is worth in plain Triton on an A100, and which Triton versions it works on.

A100, Triton 3.9.0 with PyTorch 2.16.0, block size 16, scattered pages. "Gain" is the usual
layout's time divided by the tokens-last time:

| Shape (Q / KV heads) | Sequences | Context | K 8-bit, V 8-bit: gain | vs FP16 | K 8-bit, V 4-bit: gain | vs FP16 |
|---|---|---|---|---|---|---|
| llama3-8b (32 / 8) | 8 | 8,192 | 1.22-1.39x | 1.26-1.34x | 1.13-1.16x | 1.31-1.40x |
| llama3-8b (32 / 8) | 8 | 32,768 | 1.26x | 1.46x | 1.20x | 1.58-1.59x |
| llama3-8b (32 / 8) | 8 | 131,072 | 1.28x | 1.51x | 1.24x | 1.61-1.62x |
| llama2-7b (32 / 32) | 8 | 32,768 | 1.34x | 1.39x | 1.25x | 1.50x |
| llama2-7b (32 / 32) | 8 | 131,072 | 1.34x | 1.37x | 1.26x | 1.50x |
| llama3-8b (32 / 8) | 1 | 32,768 | 1.17-1.18x | 1.17x | 1.10-1.11x | 1.17-1.19x |
| llama3-8b (32 / 8) | 1 | 131,072 | 1.25x | 1.17x | 1.17x | 1.20x |
| llama2-7b (32 / 32) | 1 | 131,072 | 1.29x | 1.35x | 1.39x | 1.51x |

llama3-8b was run twice, llama2-7b once.

- **Use it with 8-bit K.** A 4-bit K gains little: 1.01-1.06x with a band of 64, 1.05-1.07x
  plain, and 0.93-0.98x with a band of 32, all with 8 sequences at 32,768 tokens and above.
- **Short contexts lose.** On llama3-8b, one sequence at 8,192 tokens or fewer, and 8
  sequences at 2,048, mostly run at 0.84-0.96x. Those calls are launch-bound, so that is
  about 0.01 ms a call.
- **It needs Triton 3.3 or later**, and `decode_attention` raises an error below that. On
  Triton 3.0.0 the layout was slower at 32,768 tokens and above in every format (0.62-0.85x),
  and some tile sizes abort the compiler, which would take the process down with it.
- **The block size must be a power of two, up to 32**, and V must be 8-bit or 4-bit codes.
- **Appending costs more**, mostly for 8-bit V and for prefill. See
  [rope.md](rope.md#v-with-tokens-last).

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

Storing V with tokens last inside each block makes those columns contiguous, and removes
the gather on Triton 3.3 and later: see [V with tokens last](#v-with-tokens-last). Triton 3.0
compiles that layout to a longer loop than the usual one, so it is an option and not the
default.

## Against FlashInfer and FOSCAR

One attention call on the llama3-8b shape (32 query heads, 8 KV heads, head dim 128), PyTorch
2.16.0, Triton 3.9.0, two passes each. FlashInfer 0.7.8.post1 reads the same values from the same
scattered 16-token pages. It ran in FP16 and BF16, with and without tensor cores; the table shows
the fastest of the four. Its `plan()` serves all layers of a step, so its share (1/32) is a column of
its own. "Gain" is FlashInfer's call time over ours for 8-bit K with 4-bit V tokens last.

| GPU | Sequences | Context | FlashInfer | with plan / 32 | Ours, FP16 | Ours, K 8-bit V 4-bit last | Gain |
|---|---|---|---|---|---|---|---|
| A100 | 1 | 8,192 | 0.049 ms | 0.057 ms | 0.073-0.081 ms | 0.093-0.098 ms | 0.50-0.52x |
| A100 | 1 | 32,768 | 0.113 ms | 0.118 ms | 0.126-0.127 ms | 0.107 ms | 1.06x |
| A100 | 1 | 131,072 | 0.338-0.340 ms | 0.343-0.345 ms | 0.388-0.390 ms | 0.322 ms | 1.05-1.06x |
| A100 | 8 | 8,192 | 0.192 ms | 0.197 ms | 0.208 ms | 0.148-0.154 ms | 1.25-1.30x |
| A100 | 8 | 32,768 | 0.649 ms | 0.655 ms | 0.666 ms | 0.416 ms | 1.56x |
| A100 | 8 | 131,072 | 2.46 ms | 2.46 ms | 2.57 ms | 1.49 ms | 1.65-1.66x |
| H100 | 1 | 8,192 | 0.027-0.028 ms | 0.030 ms | 0.077-0.094 ms | 0.087-0.088 ms | 0.31x |
| H100 | 1 | 32,768 | 0.068-0.069 ms | 0.071 ms | 0.080-0.081 ms | 0.091-0.092 ms | 0.75x |
| H100 | 1 | 131,072 | 0.201 ms | 0.204 ms | 0.205-0.206 ms | 0.175 ms | 1.15x |
| H100 | 8 | 8,192 | 0.111 ms | 0.114 ms | 0.127 ms | 0.091 ms | 1.22-1.23x |
| H100 | 8 | 32,768 | 0.376 ms | 0.379 ms | 0.392-0.393 ms | 0.228-0.230 ms | 1.64-1.65x |
| H100 | 8 | 131,072 | 1.43 ms | 1.43 ms | 1.45 ms | 0.77 ms | 1.84x |

- **In FP16 FlashInfer is faster at every point**: by 2-5% with 8 sequences at 32,768 tokens and
  above, by 2-19% with one sequence there, and by 1.5-3.4x with one sequence at 8,192 tokens.
- **A call here costs more to launch.** On H100 with one sequence and 8,192 tokens both kernels take
  27 microseconds of GPU time, but the whole call takes 87 here and 27 in FlashInfer.
- **The split rule was fitted on A100.** On H100 the default is within 5% of the best split count at 7
  of 8 points. At the eighth, 8-bit K with 4-bit V, one sequence, 131,072 tokens, 16 splits take
  0.176 ms and 32 take 0.141 ms: 25% slower than it could be. Pass `num_splits=32` there.

**FOSCAR** ([commit fd86e0e](https://github.com/FutureMLS-Lab/FOSCAR)) runs on Hopper and Blackwell
only, so this is H100. Times are GPU time per call from FOSCAR's own harness, which flushes the L2
cache and leaves launches out. Bytes are per cached token and KV head, K and V with their scales.

| Kernel | Page | Bytes | 1 x 8,192 | 1 x 32,768 | 1 x 131,072 | 8 x 8,192 | 8 x 32,768 | 8 x 131,072 |
|---|---|---|---|---|---|---|---|---|
| FlashInfer 0.7.3, BF16 | 64 | 512 | 27 us | 65 us | 195-197 us | 107 us | 369 us | 1,414-1,415 us |
| FOSCAR INT4 | 64 | 144 | 16 us | 34 us | 80 us | 44-45 us | 121 us | 426 us |
| FOSCAR INT2 | 64 | 80 | 15 us | 26 us | 72 us | 32 us | 92-93 us | 335-347 us |
| Ours, K 4-bit V 4-bit last (unsafe for accuracy) | 16 | 136 | 26 us | 58-60 us | 160-163 us | 80-82 us | 198-199 us | 627-630 us |
| Ours, K 8-bit V 4-bit last (recommended) | 16 | 200 | 27 us | 61-62 us | 168-171 us | 85 us | 224 us | 767-770 us |
| Ours, FP16 | 16 | 512 | 29 us | 67-68 us | 199 us | 121 us | 385-387 us | 1,445-1,447 us |

- **FOSCAR INT4 is 1.7-2.1x faster than the format recommended here**, and 1.5-2.0x faster than the
  format closest to its own (4-bit K and V). On Hopper, use it.
- The page sizes differ because they have to: FOSCAR's is fixed at 64 tokens and tokens last stops at
  32. With 32-token pages the recommended format takes 220 us at 8 x 32,768 and 770 us at
  8 x 131,072 (one pass), so the page size does not explain the gap.
- This compares speed. The accuracy of FOSCAR's format was not measured here.

## In a model

Everything above times one call. `benchmarks/bench_decode_in_model.py` runs both kernels
inside Llama-3.1-8B and Qwen2.5-1.5B. It unrolls the Hugging Face model one token at a
time, and in every layer `rope_kv_append` writes the new token's K and V in the cache's
format and `decode_attention` reads the cache back. The rest of a layer (projections,
norms, MLP) is the model's own PyTorch modules, called from Python.

The baseline, "PyTorch loop" below, is the same loop over a contiguous FP16 cache with two
`torch.matmul` calls and the KV heads not expanded: PyTorch on its best layout.

All of it is on an A100 with Triton 3.9.0 and PyTorch 2.16.0, except where a row says
Triton 3.0.0. Llama-3.1-8B has FP16 weights. Qwen2.5-1.5B has FP32 weights in the
1,024-token windows and FP16 weights everywhere else.

### Accuracy with the kernels in the loop

The same measurement as [Accuracy on a model](#accuracy-on-a-model), but every token is
written by `rope_kv_append` and read by `decode_attention`. Perplexity is relative to the
model's own forward pass over the same tokens. "Emulated" repeats the laptop figure.

| K format | V format | Llama-3.1-8B | Emulated | Qwen2.5-1.5B | Emulated |
|---|---|---|---|---|---|
| FP16 | FP16 | 1.000x | | 1.000x | |
| 8-bit | 8-bit | 1.000x | 1.000x | 1.008x | 1.008x |
| 8-bit | 4-bit | 1.006x | 1.007x | 1.018x | 1.018x |
| 4-bit, band of 64 | 4-bit | 1.007x | 1.009x | 1.015x | 1.012x |
| 4-bit, band of 32 | 4-bit | 1.027x | 1.027x | 1.018x | 1.018x |
| 4-bit | 4-bit | 1.044x | 1.043x | 2,600x (broken) | 2,600x (broken) |

Scored tokens: 15,360 for Llama-3.1-8B and 30,720 for Qwen2.5-1.5B.

- **The emulation was right.** The kernels land within 0.3 points of it on every format.
- **FP16 through the kernels is the model.** Same perplexity to four digits, and the same
  next token on 99.8% (Llama-3.1-8B) and 99.9% (Qwen2.5-1.5B) of positions.

**Long context.** The prefix comes from the model's own forward pass and is loaded into
the cache with `quantize_kv`; the last 256 tokens of each sequence are then decoded
through both kernels. Perplexity of those tokens, relative to the model's own:

| Model | Context | 8-bit K, 8-bit V | 8-bit K, 4-bit V | Band of 64 | Band of 32 | Plain 4-bit |
|---|---|---|---|---|---|---|
| Llama-3.1-8B, 8 sequences | 4,096 | 1.000x | 1.002x | 1.003-1.004x | 1.034x | 1.047x |
| | 16,384 | 1.000x | 1.001x | 1.006-1.008x | 1.015x | 1.022x |
| | 32,768 | 1.001x | 1.005x | 1.006-1.008x | 1.017x | 1.029x |
| Qwen2.5-1.5B, 32 sequences | 4,096 | 1.012x | 1.020x | 1.012x | 1.015-1.017x | broken |
| | 16,384 | 1.006x | 1.010x | 1.009x | 1.013-1.016x | broken |
| | 32,768 | 1.008x | 1.014-1.016x | 1.010x | 1.012-1.013x | broken |

That is 2,048 scored tokens per Llama point and 8,192 per Qwen point, so read it as "no
worse at 32k than at 1k", not to the third digit. FP16 through the kernels is 1.000x at
every point.

**The noise floor.** The attention weights are rounded relative to the largest weight in
their tile, so the tile size the autotuner picks changes the result slightly, and every
decoded token is quantized again on its way into the cache, which amplifies that. With
each of the 8 configs pinned in turn (Llama-3.1-8B, 4,096 tokens, 2,048 scored), perplexity
spans 0.2-0.4 points for three of the coded formats and 0.8 points for a band of 32.
Configs with the same tile size give the same result. Ranges in the table above are two
passes of the same run.

### Time per decode step

Llama-3.1-8B, milliseconds for one step in which every sequence gains a token. Two passes.

| Context | Sequences | PyTorch loop | FP16 | 8-bit K, 4-bit V | Band of 64 | Plain 4-bit |
|---|---|---|---|---|---|---|
| 4,096 | 1 | 33.8-34.3 | 27.1-27.2 | 27.6-27.9 | 27.9-28.1 | 27.6-27.8 |
| 32,768 | 1 | 33.4-34.1 | 27.1-27.4 | 28.1-28.3 | 28.1 | 27.9-28.0 |
| 4,096 | 8 | 34.3-34.9 | 27.8-28.0 | 28.6-28.7 | 28.9-29.5 | 28.7-28.8 |
| 16,384 | 8 | 39.8 | 28.0-28.2 | 28.5-28.6 | 28.8-28.9 | 28.5-28.7 |
| 32,768 | 8 | 64.1 | 34.6-34.7 | 29.8-29.9 | 30.9-31.0 | 28.8-29.0 |

- **Against the PyTorch loop the kernels are 1.2-1.9x faster per step.** 1.23-1.26x in
  the small cases, where the gain is the fused append (5 ms for 32 layers against 10 ms),
  and 1.85x with 8 sequences at 32,768 tokens. On Qwen2.5-1.5B with 32 sequences at 32,768
  tokens it is 2.5x (25.3-25.6 ms against 62.9-63.1 ms).
- **The loop is bound by Python, not by the GPU.** A step never takes less than about
  27 ms for 32 layers, 0.85 ms a layer, whatever the cache holds: 18-19 ms in the model's
  other modules, 5 ms in the append calls, and the rest in launching attention.
- **So the cache format does not change the step time until attention is larger than
  that floor.** In four of the five rows a coded cache is 1-6% slower than FP16: its append
  costs 0.3 ms more per step and its reads are launch-bound. Only at 8 sequences and
  32,768 tokens does the format show: 1.16x for 8-bit K with 4-bit V, 1.12x for a band of
  64, 1.11x for a band of 32 and 1.20x for plain 4-bit. Qwen2.5-1.5B has a quarter of the
  KV heads and never gets there: 25-26 ms a step in every format, up to 32 sequences at
  32,768 tokens.
- **The per-call numbers carry over.** With attention timed by itself inside the loop at
  that point, FP16 takes 24.3 ms for 32 layers and 8-bit K with 4-bit V takes 19.9 ms:
  1.22x, inside the 1.19-1.32x measured per call.

**Triton 3.0.0** (with PyTorch 2.4.1, one pass). The floor is lower, because launches
cost less: 25.6-27.2 ms a step in the small cases, against 27.0-29.5. The format shows
less: at 8 sequences and 32,768 tokens FP16 takes 35.2 ms, 8-bit K with 4-bit V 31.9 ms
(1.10x), a band of 64 34.9 ms (1.01x), a band of 32 36.9 ms (0.95x) and plain 4-bit
33.4 ms (1.05x). The PyTorch loop takes 65.1 ms there.

### What the smaller cache buys

Sequences. Each format gets the same 56 GiB of KV cache, which is what an 80 GB A100
has left beside 15 GiB of Llama-3.1-8B weights with some headroom (peak allocation was
70-71 GiB in every run). All of them decode together, at 32,768 tokens of context:

| Cache | Sequences | Step | Tokens per second | Against FP16 | Perplexity vs model |
|---|---|---|---|---|---|
| PyTorch loop, FP16 | 14 | 104.7-104.8 ms | 134 | 0.47x | 1.000x |
| FP16 | 14 | 48.8-49.0 ms | 286-287 | 1.00x | 1.000x |
| 8-bit K, 8-bit V | 27 | 67.0-67.1 ms | 402-403 | 1.40-1.41x | 1.001x |
| 8-bit K, 4-bit V | 35 | 77.3-77.4 ms | 452-453 | 1.58x | 1.003-1.007x |
| 4-bit K with a band of 64, 4-bit V | 41 | 90.8-91.0 ms | 450-452 | 1.57x | 1.007-1.008x |
| 4-bit K with a band of 32, 4-bit V | 45 | 97.7 ms | 460-461 | 1.61x | 1.013x |
| 4-bit K, 4-bit V | 52 | 95.1-95.3 ms | 546-547 | 1.91x | 1.026-1.030x |

- **8-bit K with 4-bit V holds 2.5x the sequences and decodes 1.58x the tokens per
  second**, for 0.3-0.7% of perplexity. This is where a coded cache pays: at equal batch
  the step time barely moves, and at equal memory the batch is 2.5x larger.
- **Throughput grows less than the batch.** With the memory full the step is bound by the
  GPU, and a byte of codes takes longer to read than a byte of FP16: 56 GiB of FP16 is
  read in 38 ms a step, 55 GiB of 8-bit K with 4-bit V in 67 ms.
- **A band holds more sequences than 8-bit K, and at this context decodes no more
  tokens.** 41 or 45 sequences against 35, at the same 450-460 tokens per second. Choose
  it when the count of sequences is what matters.
- **The other sizes agree.** At 8,192 tokens (one pass): FP16 holds 56 sequences at 1,136
  tokens per second; 8-bit K with 4-bit V 143 at 1,585 (1.39x); a band of 64 166 at 1,696
  (1.49x); a band of 32 183 at 1,524 (1.34x); the PyTorch loop 56 at 556. On Qwen2.5-1.5B
  at 32,768 tokens (one pass): FP16 64 sequences at 1,586; 8-bit K with 4-bit V 163 at
  2,266 (1.43x); a band of 64 190 at 2,392 (1.51x); the PyTorch loop 64 at 542.

**With V stored tokens last** the same memory decodes about a fifth more. A separate run,
which measured both layouts side by side, two passes at 32,768 tokens on Triton 3.9.0:

| Cache (56 GiB) | Sequences | Usual layout | Tokens last | Gain | Tokens last vs FP16 | Perplexity vs model |
|---|---|---|---|---|---|---|
| FP16 | 14 | 285 tok/s | | | 1.00x | 1.000x |
| 8-bit K, 8-bit V | 27 | 399-400 tok/s | 482-484 tok/s | 1.21x | 1.69x | 1.001x |
| 8-bit K, 4-bit V | 35 | 448 tok/s | 541-542 tok/s | 1.21x | 1.90x | 1.007x |
| 4-bit K with a band of 64, 4-bit V | 41 | 449-450 tok/s | 456-458 tok/s | 1.02x | 1.60x | 1.009x |

- **8-bit K with 4-bit V becomes the clear choice**: 1.90x the tokens per second of FP16 in
  the same memory, level with plain 4-bit K and V in the usual layout (546-547), which is not
  safe. The band still holds more sequences, and decodes fewer tokens.
- **The other sizes agree** (one pass each). At 8,192 tokens, 8-bit K with 4-bit V goes from
  1,586 to 1,964 tokens per second (1.24x, and 1.73x of FP16), and 8-bit K and V from 1,532 to
  1,865. On Qwen2.5-1.5B at 32,768 tokens it goes from 2,259 to 2,794 (1.24x, and 1.76x of
  FP16), and 8-bit K and V from 2,129 to 2,689.
- **At equal batch it hardly shows.** With 8 sequences at 32,768 tokens, 8-bit K and V go
  from 32.1 to 29.6 ms a step, but 8-bit K with 4-bit V stays at 29.7-30.0 ms: its attention
  is already down at the loop's floor. At 16,384 tokens or fewer, or with one sequence, tokens
  last is 0.2-0.6 ms a step slower, from its append and from launch-bound reads.
- **The answers are the same.** Over 15,360 scored tokens in 1,024-token windows, perplexity
  is 1.000x of the model's with 8-bit V and 1.006x with 4-bit V, in either layout.

**On H100** (the same 56 GiB and 32,768 tokens, two passes, Triton 3.9.0):

| Cache | Sequences | Tokens per second | vs FP16 | With a CUDA graph | vs FP16 | Perplexity vs model |
|---|---|---|---|---|---|---|
| FP16 | 14 | 473-474 | 1.00x | 507-508 | 1.00x | 1.000x |
| 8-bit K, 8-bit V | 27 | 723-724 | 1.53x | 767 | 1.51x | 1.000-1.001x |
| 8-bit K, 8-bit V, tokens last | 27 | 774 | 1.64x | 830-832 | 1.64x | 0.999-1.000x |
| 8-bit K, 4-bit V | 35 | 891-892 | 1.88x | 952 | 1.88x | 1.006-1.007x |
| 8-bit K, 4-bit V, tokens last | 35 | 1,004-1,005 | 2.12x | 1,058-1,059 | 2.09x | 1.004-1.009x |

### Against serving engines

The same model, 56 GiB of cache and 32,768 tokens on the A100, as many sequences as each cache
holds. `benchmarks/bench_engine_decode.py` counts only the time in which every sequence is decoding,
so prefill is excluded. Two passes each, which agree within 0.1 tokens per second for the engines.

| Setup | Sequences | Tokens per second | vs vLLM FP16 |
|---|---|---|---|
| vLLM 0.36.0, FP16 | 14 | 293 | 1.00x |
| SGLang 1.0.1, FP16 | 14 | 297 | 1.02x |
| vLLM, `int8_per_token_head` | 27 | 286 | 0.98x |
| vLLM, `int4_per_token_head` | 52 | 323 | 1.11x |
| vLLM, `turboquant_k8v4` | 30 | 112 | 0.38x |
| This loop, FP16 | 14 | 286-287 | 0.98x |
| This loop, 8-bit K, 4-bit V tokens last | 35 | 545-546 | 1.86-1.87x |
| This loop, the same with a CUDA graph | 35 | 565 | 1.93x |

- **The FP16 baseline is a fair one.** This loop is within 4% of both engines in FP16.
- **It is not a like-for-like race.** An engine also schedules requests, samples and returns tokens;
  this loop decodes fixed text. vLLM ran on PyTorch 2.14.0. This loop gives the same speed there
  (286 and 544-545 tokens per second) with Triton 3.9.0 forced over the 3.8 that PyTorch pins.
- `turboquant_k8v4` keeps K in FP8, which the A100 has no hardware for, so its speed here says little
  about newer GPUs. The accuracy of vLLM's formats was not measured here.
- Both engines used `block_size` 16 where it can be set, no prefix cache, and FP16 weights. SGLang ran
  with its prefill CUDA graphs off, because they do not fit beside 56 GiB of cache on this card.

### Taking Python out of the step

`--graph` replays each step as a CUDA graph. Everything that changes between steps is a tensor
updated in place, and the wrapper is given the cache's capacity as `max_seq_len`. The harness checks
that no kernel is autotuned during the capture, and compares 40 consecutive steps, across two cache
blocks, with the same step run eagerly: no logit differed. Milliseconds per step, Llama-3.1-8B on the
A100, two passes:

| Context | Sequences | FP16, loop | K 8-bit V 4-bit last, loop | FP16, graph | K 8-bit V 4-bit last, graph | Gain with the graph |
|---|---|---|---|---|---|---|
| 4,096 | 1 | 27.5-27.6 | 28.7 | 12.5 | 12.5 | 1.00x |
| 4,096 | 8 | 28.3-28.5 | 29.4-29.6 | 16.0 | 15.2 | 1.05x |
| 32,768 | 1 | 27.7-27.8 | 28.9 | 14.9 | 14.5 | 1.03x |
| 32,768 | 8 | 34.6 | 29.6-29.7 | 32.7 | 25.0 | 1.31x |

- **The 27 ms floor was Python.** Without it a small step takes 12.5 ms, and at 8 sequences and 32,768
  tokens the format is worth 1.31x at equal batch, against 1.17x in the loop.
- **At equal memory the ratio does not move**: 299 tokens per second in FP16 and 565 with 8-bit K and
  4-bit V tokens last, 1.89x. With the memory full the GPU was already the limit.
- **A graph does not give the loop's exact tokens with a coded cache.** The fixed `max_seq_len` moves
  the split and tile boundaries, and with them the rounding of the attention weights. Over 1,024
  tokens the two choose the same next token 98% of the time on A100 and 97% on H100, about as often as
  either agrees with the FP16 cache.

**Triton 3.0.0** (one pass, 32,768 tokens, the same sequence counts). FP16 decodes 280
tokens per second; 8-bit K with 4-bit V 394 (1.41x); a band of 64 356 (1.27x); a band of
32 356 (1.27x); plain 4-bit 489 (1.75x). A band reads more slowly on Triton 3.0.0, so
there it decodes fewer tokens than 8-bit K with 4-bit V while holding more sequences.

### Reading these numbers

- **It is a Python loop.** An engine that spends less than 0.85 ms a layer outside
  attention would see the format earlier, at smaller batches and shorter contexts, as the
  runs with a CUDA graph do. This harness shows what a direct integration gets.
- **Teacher-forced, on WikiText-2.** No sampling, no task metric. A batch in the capacity
  runs repeats 4 distinct sequences.
- **Blocks are allocated in order**, one run of consecutive blocks per sequence. The
  per-call benchmarks above use scattered pages.
- **The rotation tables come from the model.** Llama 3.1 divides its slow frequencies by
  8, and tables built from `rope_theta` alone are wrong for it: 0.3% of perplexity over
  1,024 tokens, and a broken model at 32,768. The kernels take the tables as an input, so
  they need nothing for this; the caller has to pass the model's own. The band is still
  the last pairs, which that scaling only makes slower.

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

V stored tokens last is checked against the same reference, for every K format with 8-bit
and 4-bit V, over block sizes 1 to 32, bad block ids, empty sequences, every autotune config,
a 100,000-token context and a cache past 2^31 bytes.

All 176 tests pass on A100 with Triton 3.9.0 and PyTorch 2.16.0; 161 of them also run without
a GPU. All 176 also pass on H100 with the same versions. On Triton 3.0.0 with PyTorch 2.4.1, 128 pass and the 48 that read V tokens last are
skipped, because that layout needs Triton 3.3. One test checks that the Hub copy of the
kernel matches the source.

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
python benchmarks/bench_decode_attention.py --compare-layouts      # V codes: usual layout vs tokens last
python benchmarks/roofline/decode_attention_roofline.py --batch 8 \
    --output docs/figures/decode_attention_roofline.png
python benchmarks/roofline/decode_attention_roofline.py --formats --batch 8 \
    --output docs/figures/decode_attention_formats.png
```

The FlashAttention column needs `pip install flash-attn`; without it the column reads "n/a".

The runs inside a model need `pip install transformers datasets` and access to the weights:

```bash
M=meta-llama/Llama-3.1-8B
python benchmarks/bench_decode_in_model.py windows --model $M --out windows.json
python benchmarks/bench_decode_in_model.py long --model $M --batches 8,1 --out long.json
python benchmarks/bench_decode_in_model.py long --model $M --batches 8,1 --backend torch --out long_torch.json
python benchmarks/bench_decode_in_model.py capacity --model $M --contexts 32768 --kv-gib 56 --out capacity.json
python benchmarks/bench_decode_in_model.py capacity --model $M --contexts 32768 --kv-gib 56 \
    --formats fp16,k8v8,k8v8tl,k8v4,k8v4tl,band64,band64tl --out capacity_layouts.json   # tl = V tokens last
python benchmarks/bench_decode_in_model.py capacity --model $M --contexts 32768 --kv-gib 56 \
    --formats fp16,k8v4tl --graph --out capacity_graph.json                               # replay a CUDA graph
```

The comparisons with other implementations. FlashInfer compiles its kernels on first use and needs
nvcc 13. Run the engines from another folder than this repo: its `triton_kernels` package hides the
one vLLM imports.

```bash
python benchmarks/bench_vs_flashinfer.py --out vs_flashinfer.json
python benchmarks/bench_vs_foscar.py --foscar /path/to/FOSCAR --out vs_foscar.json        # Hopper
python benchmarks/bench_decode_attention.py --sweep-splits --k8v4-last --out splits.json
python /path/to/triton-kernels/benchmarks/bench_engine_decode.py vllm --model $M --out vllm.json
python /path/to/triton-kernels/benchmarks/bench_engine_decode.py sglang --model $M --out sglang.json
```

`--backend reference` runs the same loop on the PyTorch references of both kernels, which
needs no GPU and is how the harness itself was checked.

## Related work

- **FOSCAR** ([arXiv 2611.09722](https://arxiv.org/abs/2611.09722),
  [code](https://github.com/FutureMLS-Lab/FOSCAR)) reads 2-bit and 4-bit caches on Hopper and
  Blackwell. It published two ideas this kernel also uses: affine folding, which moves the scale
  and offset off the individual values and onto the other operand or the output of each matrix
  product, and, in its Hopper kernel (Appendix A.1), packing V by the transposed tile. It goes
  further on both, with warp-specialized pipelines and 2-bit codes.
- **vLLM** 0.36 ships `int8_per_token_head` and `int4_per_token_head` caches, read by Triton
  kernels of its own. The 4-bit one rotates K and V before quantizing them.
- **Block-GTQ** ([arXiv 2606.24033](https://arxiv.org/abs/2606.24033)) assigns bits to each rotary
  block of the key by a query-key energy score. The band here is a fixed, much simpler rule from
  a related observation.

## Limitations and future work

- **Coded caches are instruction-bound.** A 4-bit cache runs at about a third of its
  bandwidth bound. Storing V tokens last removes the byte gather for V, not the rest.
- **V tokens last is one more layout to keep track of.** The append and the read must be
  given the same flag; the shape check catches a mismatch on ordinary shapes. The layout
  has been timed on Triton 3.9.0 only. On 3.3-3.8 it was compiled, not run.
- **No FP8.** The 8-bit format is linear integer codes.
- **Plain 4-bit K loses accuracy**, and breaks some models. Use 8-bit K or a banded 4-bit
  K: see [Accuracy on a model](#accuracy-on-a-model).
- **A banded K is slower to read than 8-bit K**, and slower than FP16 with one sequence.
  It buys memory, not speed.
- **The band assumes a fully rotated head** with the standard frequencies, where the last
  pairs turn slowest. A partly rotated head (gpt-neox-20b) cannot use it.
- **Accuracy is measured on three models**, with perplexity on one dataset: all three by
  emulating the format in PyTorch, and two of them again with the kernels in the loop, up
  to 32,768 tokens. No task metric, and no model larger than 8B.
- **In a Python decode loop the format does not change the time per token** until
  attention outgrows the loop's own overhead. A CUDA graph removes most of that overhead:
  see [Taking Python out of the step](#taking-python-out-of-the-step).
- **Not integrated into a serving engine.** The model runs are a harness around Hugging Face
  modules, compared with vLLM and SGLang but not running inside them, and the cache's blocks are
  allocated in order.
- **Slower than FlashInfer in FP16 and on short single-sequence calls**, where launching the
  kernels costs more than running them, and slower than FOSCAR on H100: see
  [Against FlashInfer and FOSCAR](#against-flashinfer-and-foscar).
- **Writing a coded cache**: `rope_kv_append` writes this format directly, bit for bit
  what `quantize_kv` gives on an FP16 cache. See [rope.md](rope.md#writing-a-quantized-cache).
- **Tuning noise with one sequence.** In one run the autotuner picked a config that took
  0.56 ms on a 4-bit point the benchmark measured at 0.39 ms.
- **Tuned on A100 and Triton 3.0.0 only.** The split rule and the config list come from
  one card and one compiler version. On H100 the default split count costs 25% at one of the 8
  points swept, and up to 5% at the others.
- **AMD MI300X**: the kernels compile for it, but have not run on the hardware.
- **Triton 3.10** will turn FP fusion off by default, so both kernels ask for it. Without that,
  8-bit K with 4-bit V tokens last is about 4% slower per call (A100, 8 sequences, 32,768 tokens and
  above). On Triton 3.9.0 with the default turned off, the kernels compile to the same code as with
  it on, and every test passes. A band with V tokens last is the exception: fusion makes it 4-13%
  slower at those sizes, as it always has here. Triton 3.10 itself is not out yet and was not tested.
- **Multiple GPUs**: not tested with tensors on a GPU other than the current device.
- **`max_seq_len`**: without it the call reads `seq_lens.max()`, which forces a device sync.
