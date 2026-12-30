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

The cache can also be stored as **8-bit or 4-bit codes**: 1.9x or 3.8x less memory. With 8
sequences and 32k or more tokens a 4-bit cache is 1.33-1.47x faster than FP16; with one
sequence it is about level on GQA shapes.

Numbers for the 4-bit cache are from Triton 3.9.0 with PyTorch 2.16.0. The FP16 numbers are
from Triton 3.0.0 with PyTorch 2.4.1; at long context they are the same on Triton 3.9.0.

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

A 4-bit cache:

```python
k_codes, k_qparams = attn.quantize_kv(k_cache, bits=4)     # uint8 (blocks, block_size, kv_heads, D // 2)
v_codes, v_qparams = attn.quantize_kv(v_cache, bits=4)
out = attn.decode_attention(q, k_codes, v_codes, block_table, seq_lens, max_seq_len=1024,
                            k_qparams=k_qparams, v_qparams=v_qparams)
```

[`bassrehab/rope`](https://huggingface.co/bassrehab/rope) writes this format directly:
its `rope_kv_append` takes the same `k_qparams` and `v_qparams` and stores rotated K and V
as codes, bit for bit what `quantize_kv` gives on an FP16 cache.

## Public API

| Symbol | Purpose |
|--------|---------|
| `decode_attention(q, k_cache, v_cache, block_table, seq_lens, scale=None, max_seq_len=None, num_splits=None, k_qparams=None, v_qparams=None)` | One query per sequence over that sequence's cache. Returns `(B, q_heads, D)`. |
| `quantize_kv(cache, bits=4)` | Quantize a K or V cache to 8-bit or 4-bit codes. Returns `(codes, qparams)`. |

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
- The 8-bit format is linear integer codes, **not FP8**. The kernel cannot read an FP8 cache.

## What to expect from a coded cache

A coded cache saves memory more than time. It is bound by instructions per element, not by
bandwidth: the 4-bit path reaches 36-39% of plain-copy bandwidth on its bytes. The
tests show the kernel computes attention over the dequantized values; what 4 bits per
element does to a model's output is not evaluated here.

## Supported hardware

| Backend | Status |
|---------|--------|
| NVIDIA A100 (SM80) | Correctness + benchmarks |
| NVIDIA H100 (SM90) | Compiles; not benchmarked |
| AMD MI300X (ROCm via Triton) | Compiles; pending correctness validation |

## Status

**Version 1.** Load with `version=1`. Correctness validated on A100 (73/73) on Triton 3.0.0
and on Triton 3.9.0, including BF16, a 100,000-token context and a cache past 2^31 elements. Source, roofline analysis, and
writeup: <https://github.com/bassrehab/triton-kernels>.
