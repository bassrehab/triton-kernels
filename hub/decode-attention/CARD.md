---
license: mit
tags:
- kernel
- triton
- attention
- kv-cache
- quantization
- llm-inference
---

# Decode attention over a paged KV cache (Triton, universal)

A cross-platform, Triton-native **decode-time attention** kernel. During decoding each
sequence has one new query, and it attends over everything cached so far. Almost all of the
work is reading K and V, so at long context this is the memory-bound step of a decode layer.

`decode_attention` reads a paged cache through a block table and handles grouped-query
attention without expanding the cache. On an A100, with 8 sequences and 32k or more tokens
of context, it moves data at **78-90% of the card's peak bandwidth**, as fast as a plain
memory copy. It is 1.1-3.8x faster than the best PyTorch formulation and within 14% of
FlashAttention's CUDA kernel on GQA shapes, while reading a paged cache that FlashAttention
cannot read directly.

The cache can also be stored as **8-bit or 4-bit codes**, and K and V can use different
formats.

- **Use 8-bit K with 4-bit V**: 2.6x less memory than FP16, 1.19-1.32x faster with 8
  sequences at 32k or more tokens, and within 2% of floating-point perplexity on the three
  models measured.
- **On Triton 3.3 or later, store that V with tokens last** (`v_tokens_last=True`): the same
  codes in another order, 1.50-1.62x faster than FP16 instead of 1.19-1.32x.
- **For less memory, use a banded 4-bit K** (`quantize_kv(k, bits=4, band=64)`), which
  keeps the 64 slowest-rotating key elements at 8 bits: 3.0x less memory, 1.13-1.26x
  faster, and the same accuracy. A band of 32 is 3.3x less memory and loses up to 3%.
- **Plain 4-bit K is not safe.** It is the fastest (1.33-1.47x) and smallest (3.8x), costs
  4-8% perplexity on two models, and the third stops working.

See "What to expect from a coded cache" below. Numbers for coded caches are from Triton
3.9.0 with PyTorch 2.16.0. The FP16 numbers are from Triton 3.0.0 with PyTorch 2.4.1; at
long context they are the same on Triton 3.9.0.

## Usage

```python
import torch
from kernels import get_kernel

# trust_remote_code=True is required until the publisher is on the trusted list.
attn = get_kernel("bassrehab/decode-attention", version=1, trust_remote_code=True)

B, D, block_size = 4, 128, 16
q = torch.randn(B, 32, D, device="cuda", dtype=torch.float16)            # one query per sequence
k_cache = torch.randn(4096, block_size, 8, D, device="cuda", dtype=torch.float16)
v_cache = torch.randn_like(k_cache)                                      # (blocks, block_size, kv_heads, D)
block_table = torch.randperm(4096, device="cuda")[: B * 64].view(B, 64)  # physical block per logical block
seq_lens = torch.tensor([1000, 37, 512, 1024], device="cuda")

out = attn.decode_attention(q, k_cache, v_cache, block_table, seq_lens, max_seq_len=1024)   # (B, 32, D)
```

A coded cache, with 8-bit K and 4-bit V:

```python
k_codes, k_qparams = attn.quantize_kv(k_cache, bits=8)     # int8  (blocks, block_size, kv_heads, D)
v_codes, v_qparams = attn.quantize_kv(v_cache, bits=4)     # uint8 (blocks, block_size, kv_heads, D // 2)
out = attn.decode_attention(q, k_codes, v_codes, block_table, seq_lens, max_seq_len=1024,
                            k_qparams=k_qparams, v_qparams=v_qparams)

# Smaller: 4-bit keys with their 64 slowest-rotating elements kept at 8 bits (head dim 128 or more).
k_codes, k_qparams = attn.quantize_kv(k_cache, bits=4, band=64)   # int8 (..., 64 + (D - 64) // 2), qparams (..., 4)
out = attn.decode_attention(q, k_codes, v_codes, block_table, seq_lens, max_seq_len=1024,
                            k_qparams=k_qparams, v_qparams=v_qparams)
```

Faster on Triton 3.3 or later: the same V codes with tokens last inside each block.

```python
v_last = v_codes.permute(0, 2, 3, 1).contiguous()          # (blocks, kv_heads, bytes, block_size)
out = attn.decode_attention(q, k_codes, v_last, block_table, seq_lens, max_seq_len=1024,
                            k_qparams=k_qparams, v_qparams=v_qparams, v_tokens_last=True)
```

[`bassrehab/rope`](https://huggingface.co/kernels/bassrehab/rope) writes these formats directly:
its `rope_kv_append` takes the same `k_qparams`, `v_qparams` and `v_tokens_last` and stores
rotated K and V as codes, bit for bit what `quantize_kv` gives on an FP16 cache.

## Public API

| Symbol | Purpose |
|--------|---------|
| `decode_attention(q, k_cache, v_cache, block_table, seq_lens, scale=None, max_seq_len=None, num_splits=None, k_qparams=None, v_qparams=None, interleaved=False, v_tokens_last=False)` | One query per sequence over that sequence's cache. Returns `(B, q_heads, D)`. |
| `quantize_kv(cache, bits=4, band=0, interleaved=False)` | Quantize a K or V cache to 8-bit or 4-bit codes. `band=32` or `64` keeps that many slow-rotating K elements at 8 bits. Returns `(codes, qparams)`. |

## Conventions and layouts

- **Queries** are `(B, q_heads, D)`, one decode step per sequence.
- **Caches** are paged: `(num_blocks, block_size, kv_heads, D)`. Token `t` of sequence `b` is in
  block `block_table[b, t // block_size]` at offset `t % block_size`. A contiguous cache is the
  same layout with consecutive block ids.
- **GQA / MQA**: `q_heads` must be a multiple of `kv_heads`; query head `h` reads KV head
  `h // (q_heads // kv_heads)`.
- **Lengths**: `seq_lens` gives the cached tokens per sequence. An empty sequence gets zeros.
  Block ids outside the cache are skipped. Pass `max_seq_len` when you have it; the default
  reads `seq_lens.max()`, which forces a device sync.
- **Coded caches**: `int8` codes with last dim `D` (8-bit), or `uint8` with last dim `D // 2`
  (4-bit, element `2i` in the low nibble of byte `i`). Each cached token of each head has its
  own range, `value = step * code + zero`, stored as `(step, zero)` in the qparams tensor.
  K and V can use different formats.
- **Banded K**: `int8` with last dim `band + (D - band) // 2` and four qparams per token. The
  band's 8-bit codes come first, then the other elements as 4-bit codes. Pass
  `interleaved=True` to `quantize_kv` and `decode_attention` if the rotary embedding pairs
  elements `(2i, 2i + 1)`; the default is `(i, i + D / 2)`, as in Hugging Face models.
- **V with tokens last** (`v_tokens_last=True`): codes of shape
  `(num_blocks, kv_heads, bytes, block_size)`; `v_qparams` keeps its usual shape. Needs coded V,
  a block size that is a power of two up to 32, and Triton 3.3 or later. Below that the call
  raises an error, because Triton 3.0 and 3.1 can abort while compiling this layout.
- The 8-bit format is linear integer codes, **not FP8**. The kernel cannot read an FP8 cache.

## What to expect from a coded cache

A coded cache saves memory more than time. It is bound by instructions per element, not by
bandwidth: the 4-bit path reaches 36-39% of plain-copy bandwidth on its bytes.

**Accuracy.** Perplexity on WikiText-2 against the same model in floating point, with every
attention layer reading K and V through the format (emulated in PyTorch, 1,024-token
windows, 15,360-30,720 scored tokens):

| K format | V format | SmolLM2-135M | Qwen2.5-1.5B | Llama-3.1-8B | K + V memory at D = 128 |
|---|---|---|---|---|---|
| 8-bit | 8-bit | 1.001x | 1.008x | 1.000x | 1.94x less |
| 8-bit | 4-bit | 1.006x | 1.018x | 1.007x | 2.56x less |
| 4-bit, band of 64 | 4-bit | head dim too small | 1.012x | 1.009x | 2.98x less |
| 4-bit, band of 32 | 4-bit | 1.009x | 1.018x | 1.027x | 3.28x less |
| 4-bit | 4-bit | 1.082x | 2,600x (broken) | 1.043x | 3.76x less |

Most of a key is the same for every token, and with one range per row that fixed part sets
the step. On Qwen2.5-1.5B the first layer's keys are about 40 times larger than those of
later layers and almost entirely fixed, in the slowest-rotating elements; plain 4-bit codes
scramble that layer's attention. The band takes those elements out of the 4-bit range.

**Speed** (A100, Triton 3.9.0, speedup over FP16 at 32k or more tokens):

| K format (V 4-bit) | 8 sequences | 1 sequence, GQA shapes |
|---|---|---|
| 8-bit | 1.19-1.32x | 1.03-1.06x |
| 4-bit, band of 64 | 1.13-1.26x | 0.88-0.93x |
| 4-bit, band of 32 | 1.11-1.23x | 0.81-0.90x |
| 4-bit | 1.33-1.47x | 1.01-1.05x |

A banded K is slower than FP16 with one sequence on GQA shapes, and on Triton 3.0.0 it is
no faster than FP16 with eight. It buys memory, not speed. This is three models and one metric. Details:
<https://github.com/bassrehab/triton-kernels/blob/main/docs/decode_attention.md#accuracy-on-a-model>.

**V with tokens last** (same setup, 8 sequences at 32k or more tokens, speedup over FP16):

| Format | Usual layout | Tokens last |
|---|---|---|
| 8-bit K, 8-bit V | 1.03-1.18x | 1.37-1.51x |
| 8-bit K, 4-bit V | 1.19-1.32x | 1.50-1.62x |

With one sequence it is 1.17-1.51x. A 4-bit K, banded or not, gains at most 7% with 8
sequences and a band of 32 loses up to 7%. At 2,048 tokens on GQA shapes it is slower, by about
0.01 ms a call. Appending costs 4% more for a long GQA prefill with 4-bit V and about 25% more
with 8-bit V.

**In a model.** Llama-3.1-8B on an A100, decoding one token at a time with this kernel and
`bassrehab/rope`'s `rope_kv_append` in every layer and the rest of the model in PyTorch
(Triton 3.9.0). Each cache format gets the same 56 GiB, at 32,768 tokens of context:

| Cache | Sequences that fit | Tokens per second | Perplexity vs the model |
|---|---|---|---|
| FP16, PyTorch attention | 14 | 134 | 1.000x |
| FP16 | 14 | 286 | 1.000x |
| 8-bit K, 4-bit V | 35 | 452 | 1.003-1.007x |
| 8-bit K, 4-bit V with tokens last | 35 | 542 | 1.007x |
| 4-bit K with a band of 64, 4-bit V | 41 | 451 | 1.007-1.008x |
| 4-bit K with a band of 32, 4-bit V | 45 | 460 | 1.013x |

- With the kernels in the loop, perplexity lands within 0.3 points of the emulated table
  above, and stays there at 32,768 tokens.
- At equal batch the format barely changes the time per token: a Python decode loop spends
  about 27 ms a step outside attention, and the format only shows (1.16x for 8-bit K with
  4-bit V) at 8 sequences and 32,768 tokens. The gain is in how many sequences fit.
- On Triton 3.0.0 the same run gives 280 tokens per second for FP16, 394 for 8-bit K with
  4-bit V, and 356 for either band.
- Pass the model's own rotation tables to `rope_kv_append`. Llama 3.1 scales its slow
  frequencies, and tables built from `rope_theta` alone break it at long context.

Details: <https://github.com/bassrehab/triton-kernels/blob/main/docs/decode_attention.md#in-a-model>.

## Supported hardware

| Backend | Status |
|---------|--------|
| NVIDIA A100 (SM80) | Correctness + benchmarks |
| NVIDIA H100 (SM90) | Correctness + benchmarks |
| AMD MI300X (ROCm via Triton) | Compiles; pending correctness validation |

## Status

**Version 1.** Load with `version=1`. Correctness validated on A100 and H100: 176/176 tests on
Triton 3.9.0, and 128 on Triton 3.0.0 (A100 only), where the other 48 need `v_tokens_last`. That includes
BF16, a 100,000-token context and a cache past 2^31 elements. `v_tokens_last` is a new optional
argument; existing calls are unchanged. Source, roofline analysis, and writeup: <https://github.com/bassrehab/triton-kernels>.
