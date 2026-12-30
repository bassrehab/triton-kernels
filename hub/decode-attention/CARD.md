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
formats. **Use 8-bit K with 4-bit V**: 2.6x less memory than FP16, 1.17x faster on
llama3-8b shapes with 8 sequences and 32k tokens, and within 2% of FP perplexity on the two
small models measured. With K and V both at 4 bits the kernel is 1.33-1.47x faster than
FP16 and the cache is 3.8x smaller, but **4-bit K costs accuracy**: 8% perplexity on one
model, and the other stops working. See "What to expect from a coded cache" below.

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

A coded cache, with 8-bit K and 4-bit V:

```python
k_codes, k_qparams = attn.quantize_kv(k_cache, bits=8)     # int8  (blocks, block_size, kv_heads, D)
v_codes, v_qparams = attn.quantize_kv(v_cache, bits=4)     # uint8 (blocks, block_size, kv_heads, D // 2)
out = attn.decode_attention(q, k_codes, v_codes, block_table, seq_lens, max_seq_len=1024,
                            k_qparams=k_qparams, v_qparams=v_qparams)
```

[`bassrehab/rope`](https://huggingface.co/kernels/bassrehab/rope) writes this format directly:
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
bandwidth: the 4-bit path reaches 36-39% of plain-copy bandwidth on its bytes.

**Accuracy.** Perplexity on WikiText-2 against the same model in FP, with every attention
layer reading K and V through the format (emulated in PyTorch, 1,024-token windows, 30,720
scored tokens):

| K / V format | SmolLM2-135M | Qwen2.5-1.5B | K + V memory at D = 128 |
|---|---|---|---|
| 8-bit / 8-bit | 1.001x | 1.008x | 1.94x less |
| 8-bit / 4-bit | 1.006x | 1.018x | 2.56x less |
| 4-bit / 4-bit | 1.082x | 2,600x (broken) | 3.76x less |

4-bit V costs about 1%. 4-bit K is not safe with one range per token: on Qwen2.5-1.5B the
first layer's keys are about 40 times larger than those of later layers, and quantizing
them to 4 bits scrambles that layer's attention. Qwen2.5-1.5B gives the same picture in
4,096-token windows. This is two small models and one metric; no Llama-3-class model was
measured. Details:
<https://github.com/bassrehab/triton-kernels/blob/main/docs/decode_attention.md#accuracy-on-a-model>.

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
