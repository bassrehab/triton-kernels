"""
Decode attention and the quantizing append inside a real model.

Every other benchmark in this repo times one kernel call. This one unrolls a Hugging Face
Llama-style decoder (Llama, Qwen2, SmolLM2) one token at a time and puts `rope_kv_append`
and `decode_attention` where the model's own attention was, so that the numbers are those
of a decode step: every layer appends the new token's K and V to its cache in the cache's
format and attends over what is stored.

Three experiments:

  windows  Teacher-forced perplexity on WikiText-2 (test), 1,024-token windows stepped by
           half a window, second half scored. Every token is written by `rope_kv_append`
           and read by `decode_attention`. The reference is the model's own forward pass.
  long     A long context is prefilled by the model's own forward pass and loaded into the
           cache in each format with `quantize_kv` (the same bytes the append writes). Then
           `--steps` tokens are decoded: time per step, where the time goes, cache bytes,
           and the perplexity of the decoded tokens.

  capacity One context length, and for each format as many sequences as fit in a fixed
           number of bytes of KV cache (`--kv-gib`). What a smaller cache buys on one GPU:
           sequences held, and tokens per second with all of them decoding.

Backends:

  kernel     The Triton kernels, one cache format per run (`--formats`).
  torch      The same loop over a contiguous FP16 cache with `torch.matmul`: K and V are
             read once each, with no gather and no expansion of the KV heads. The baseline.
  reference  The PyTorch references of both kernels. Slow; it checks this harness on a
             machine without a GPU.

Usage:
  python benchmarks/bench_decode_in_model.py windows --model Qwen/Qwen2.5-1.5B --out w.json
  python benchmarks/bench_decode_in_model.py long --model meta-llama/Llama-3.1-8B \
      --contexts 4096,32768 --batches 8,1 --out l.json
"""
import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# name: (K bits, K band, V bits). 0 bits is FP16. A name ending in "tl" is the same format with
# the V codes stored tokens last (`v_tokens_last`).
FORMATS: Dict[str, Tuple[int, int, int]] = {
    "fp16": (0, 0, 0),
    "k8v8": (8, 0, 8),
    "k8v4": (8, 0, 4),
    "band64": (4, 64, 4),
    "band32": (4, 32, 4),
    "k4v4": (4, 0, 4),
    "k8v8tl": (8, 0, 8),
    "k8v4tl": (8, 0, 4),
    "band64tl": (4, 64, 4),
}
DEFAULT_FORMATS = [name for name in FORMATS if not name.endswith("tl")]
BLOCK_SIZE = 16


def row_bytes(D: int, bits: int, band: int = 0) -> int:
    """Bytes one cached token of one KV head takes, with its scale and offset."""
    if bits == 0:
        return 2 * D
    if band:
        return band + (D - band) // 2 + 8
    return (D if bits == 8 else D // 2) + 4


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


class Clock:
    """Splits a decode step into append, attention and everything else.

    Synchronizes the device at every lap, which slows the step down, so it is only used in
    a pass of its own and never for the headline time.
    """

    def __init__(self, device: torch.device, on: bool):
        self.device, self.on = device, on
        self.total: Dict[str, float] = {"append": 0.0, "attention": 0.0, "other": 0.0}
        self.last = 0.0

    def start(self) -> None:
        if self.on:
            sync(self.device)
            self.last = time.perf_counter()

    def lap(self, name: str) -> None:
        if self.on:
            sync(self.device)
            now = time.perf_counter()
            self.total[name] += now - self.last
            self.last = now


def cos_sin(n: int, inv_freq: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """(n, D // 2) rotation tables from the model's own frequencies, angles in FP64 as in `rope_cos_sin`."""
    angles = torch.arange(n, dtype=torch.float64)[:, None] * inv_freq[None, :]
    return angles.cos().float().to(device), angles.sin().float().to(device)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotary embedding with element i paired with i + D / 2, as Hugging Face does."""
    half = x.shape[-1] // 2
    a, b = x[..., :half].float(), x[..., half:].float()
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(x.dtype)


class PagedCache:
    """K and V of every layer in the layout `decode_attention` reads, in one format.

    Each sequence owns a run of consecutive blocks, so token t of sequence b is slot
    b * capacity + t.
    """

    def __init__(self, fmt: str, layers: int, B: int, capacity: int, HK: int, D: int,
                 device: torch.device, share: Optional["PagedCache"] = None):
        self.fmt, self.B, self.HK, self.D = fmt, B, HK, D
        self.k_bits, self.band, self.v_bits = FORMATS[fmt]
        self.v_tokens_last = fmt.endswith("tl")
        if share is not None:
            # The first B sequences of an FP16 cache that already exists.
            self.blocks, self.capacity = share.blocks, share.capacity
            self.k, self.v, self.kq, self.vq = share.k, share.v, share.kq, share.vq
        else:
            self.blocks = -(-capacity // BLOCK_SIZE)
            self.capacity = self.blocks * BLOCK_SIZE
            shape = (B * self.blocks, BLOCK_SIZE, HK)
            self.k, self.v, self.kq, self.vq = [], [], [], []
            for _ in range(layers):
                k, kq = self._alloc(shape, self.k_bits, self.band, device)
                v, vq = self._alloc(shape, self.v_bits, 0, device)
                if self.v_tokens_last:
                    v = v.view(v.shape[0], HK, v.shape[-1], BLOCK_SIZE)       # still all zeros
                self.k.append(k), self.kq.append(kq), self.v.append(v), self.vq.append(vq)
        self.table = torch.arange(B * self.blocks, device=device).view(B, self.blocks)
        self.base = torch.arange(B, device=device) * self.capacity

    def _alloc(self, shape: Tuple[int, ...], bits: int, band: int, device: torch.device):
        if bits == 0:
            return torch.zeros(*shape, self.D, dtype=torch.float16, device=device), None
        width = self.D if bits == 8 else band + (self.D - band) // 2
        dtype = torch.int8 if bits == 8 or band else torch.uint8
        return (torch.zeros(*shape, width, dtype=dtype, device=device),
                torch.zeros(*shape, 4 if band else 2, dtype=torch.float16, device=device))

    def rows(self, tensor: torch.Tensor, b: int, n: int) -> torch.Tensor:
        """The first n tokens of sequence b as (n, kv_heads, width)."""
        return tensor.view(-1, self.HK, tensor.shape[-1])[b * self.capacity: b * self.capacity + n]

    def store(self, name: str, layer: int, b: int, s: int, rows: torch.Tensor) -> None:
        """Write (n, kv_heads, width) rows as tokens s, s + 1, ... of sequence b into "k", "v", "kq" or "vq".

        s must be the first token of a block.
        """
        dst = getattr(self, name)[layer]
        first = b * self.capacity + s
        if name != "v" or not self.v_tokens_last:
            dst.view(-1, self.HK, dst.shape[-1])[first:first + rows.shape[0]] = rows
            return
        blocks = -(-rows.shape[0] // BLOCK_SIZE)
        whole = rows.new_zeros(blocks * BLOCK_SIZE, *rows.shape[1:])
        whole[:rows.shape[0]] = rows
        dst[first // BLOCK_SIZE: first // BLOCK_SIZE + blocks] = (
            whole.view(blocks, BLOCK_SIZE, *rows.shape[1:]).permute(0, 2, 3, 1))

    def write_prefix(self, layer: int, b: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Store FP16 K and V of shape (kv_heads, n, D), as the model's own cache holds them."""
        n = k.shape[1]
        self.rows(self.k[layer], b, n).copy_(k.transpose(0, 1))
        self.rows(self.v[layer], b, n).copy_(v.transpose(0, 1))

    def load(self, master: "PagedCache", n: int, quantize, chunk: int = 32768) -> None:
        """Quantize the first n tokens of each sequence of an FP16 cache into this one."""
        for layer in range(len(self.k)):
            for b in range(self.B):
                for src, name, bits, band in ((master.k[layer], "k", self.k_bits, self.band),
                                              (master.v[layer], "v", self.v_bits, 0)):
                    for s in range(0, n, chunk):
                        codes, q = quantize(master.rows(src, b, n)[s:s + chunk], bits, band)
                        self.store(name, layer, b, s, codes)
                        self.store(name + "q", layer, b, s, q)

    def fill(self, master: "PagedCache", n: int, quantize, chunk: int = 32768) -> None:
        """Load the first n tokens of every sequence from an FP16 cache held on another device.

        Sequence b gets sequence b % master.B, so a few prefilled sequences can fill a
        batch of any size.
        """
        device = self.k[0].device
        for layer in range(len(self.k)):
            for src, name, bits, band in ((master.k[layer], "k", self.k_bits, self.band),
                                          (master.v[layer], "v", self.v_bits, 0)):
                for m in range(min(master.B, self.B)):
                    for s in range(0, n, chunk):
                        rows = master.rows(src, m, n)[s:s + chunk].to(device)
                        codes, q = (rows, None) if bits == 0 else quantize(rows, bits, band)
                        for b in range(m, self.B, master.B):
                            self.store(name, layer, b, s, codes)
                            if q is not None:
                                self.store(name + "q", layer, b, s, q)

    def nbytes(self) -> int:
        """Bytes allocated for K, V and their scales and offsets."""
        return sum(t.numel() * t.element_size() for group in (self.k, self.v, self.kq, self.vq)
                   for t in group if t is not None)


class KernelAttention:
    """`rope_kv_append` then `decode_attention`, over a PagedCache."""

    name = "kernel"

    def __init__(self, cache: PagedCache, cos: torch.Tensor, sin: torch.Tensor):
        from triton_kernels.decode_attention import decode_attention
        from triton_kernels.rope import rope_kv_append
        self.append, self.read = rope_kv_append, decode_attention
        self.cache, self.cos, self.sin = cache, cos, sin

    def begin(self, t: int, B: int) -> None:
        # One row of the tables per appended token: every sequence is at position t.
        self.c = self.cos[t:t + 1].expand(B, -1).contiguous()
        self.s = self.sin[t:t + 1].expand(B, -1).contiguous()
        self.slots = self.cache.base + t
        self.lens = torch.full((B,), t + 1, dtype=torch.int64, device=self.cos.device)
        self.t = t

    def attend(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, clock: Clock) -> torch.Tensor:
        c = self.cache
        q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
        q_rot = self.append(q, k, v, self.c, self.s, c.k[layer], c.v[layer], self.slots,
                            k_qparams=c.kq[layer], v_qparams=c.vq[layer], v_tokens_last=c.v_tokens_last)
        clock.lap("append")
        out = self.read(q_rot, c.k[layer], c.v[layer], c.table, self.lens, max_seq_len=self.t + 1,
                        k_qparams=c.kq[layer], v_qparams=c.vq[layer], v_tokens_last=c.v_tokens_last)
        clock.lap("attention")
        return out


class GraphKernelAttention(KernelAttention):
    """The same two kernels with nothing that changes between steps outside a GPU buffer.

    A CUDA graph replays fixed launches, so the position-dependent inputs are updated in
    place and the context length the wrapper sees is the cache's capacity. The kernel still
    reads the real lengths from `lens`.
    """

    def __init__(self, cache: PagedCache, cos: torch.Tensor, sin: torch.Tensor):
        super().__init__(cache, cos, sin)
        super().begin(0, cache.B)
        self.t = cache.capacity - 1

    def begin(self, t: int, B: int) -> None:
        self.c.copy_(self.cos[t:t + 1].expand(B, -1))
        self.s.copy_(self.sin[t:t + 1].expand(B, -1))
        torch.add(self.cache.base, t, out=self.slots)
        self.lens.fill_(t + 1)


class ReferenceAttention(KernelAttention):
    """The PyTorch references of both kernels, behind the same calls."""

    name = "reference"

    def __init__(self, cache: PagedCache, cos: torch.Tensor, sin: torch.Tensor):
        self.cache, self.cos, self.sin = cache, cos, sin

    def attend(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, clock: Clock) -> torch.Tensor:
        from reference.decode_attention_reference import decode_attention_reference, dequantize_kv_reference
        from reference.rope_reference import rope_kv_append_coded_reference
        c = self.cache
        q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
        # The references know one layout; a tokens-last V is turned around them.
        v_cache = c.v[layer].permute(0, 3, 1, 2).contiguous() if c.v_tokens_last else c.v[layer]
        q_rot, c.k[layer], v_cache, c.kq[layer], c.vq[layer] = rope_kv_append_coded_reference(
            q, k, v, self.c, self.s, c.k[layer], v_cache, c.kq[layer], c.vq[layer], self.slots)
        c.v[layer] = v_cache.permute(0, 2, 3, 1).contiguous() if c.v_tokens_last else v_cache
        kf = c.k[layer] if c.k_bits == 0 else dequantize_kv_reference(c.k[layer], c.kq[layer], c.k_bits, band=c.band)
        vf = v_cache if c.v_bits == 0 else dequantize_kv_reference(v_cache, c.vq[layer], c.v_bits)
        return decode_attention_reference(q_rot.float(), kf.float(), vf.float(), c.table, self.lens)


class TorchAttention:
    """The baseline: a contiguous (B, kv_heads, T, D) cache and two matmuls."""

    name = "torch"

    def __init__(self, k: List[torch.Tensor], v: List[torch.Tensor], cos: torch.Tensor, sin: torch.Tensor):
        self.k, self.v, self.cos, self.sin = k, v, cos, sin
        self.positions = torch.arange(k[0].shape[2], device=cos.device)

    def begin(self, t: int, B: int) -> None:
        self.c, self.s, self.t = self.cos[t], self.sin[t], t
        # subhadipmitra@, 2027-01-02: attend over the whole allocation and mask what is not
        # written yet. Slicing the cache to the current length would make it non-contiguous
        # over the batch, and matmul would then copy all of K and V on every step.
        self.future = self.positions > t

    def attend(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, clock: Clock) -> torch.Tensor:
        K, V = self.k[layer], self.v[layer]
        B, HK, _, D = K.shape
        q_rot = rotate(q.to(K.dtype), self.c, self.s)
        K[:, :, self.t] = rotate(k.to(K.dtype), self.c, self.s)
        V[:, :, self.t] = v.to(V.dtype)
        clock.lap("append")
        # subhadipmitra@, 2027-01-02: scale the query before the product, not the scores
        # after it. Qwen2.5-1.5B has keys with a norm near 800 in its first layer, and an
        # FP16 product of unscaled Q and K overflowed to NaN there. PyTorch's own attention
        # scales first as well; the kernel accumulates in FP32 and has no such limit.
        q_rot = (q_rot.float() * D ** -0.5).to(K.dtype)
        # Query heads grouped by the KV head they read: nothing is expanded.
        scores = torch.matmul(q_rot.view(B, HK, -1, D), K.transpose(-1, -2)).float()
        scores.masked_fill_(self.future, float("-inf"))
        out = torch.matmul(torch.softmax(scores, dim=-1).to(V.dtype), V).view(B, -1, D)
        clock.lap("attention")
        return out


class Decoder:
    """A Llama-style Hugging Face decoder, unrolled so the attention can be swapped."""

    def __init__(self, name: str, dtype: torch.dtype, device: torch.device):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
        cfg = self.model.config
        self.body, self.device = self.model.model, device
        self.layers = self.body.layers
        self.HQ, self.HK = cfg.num_attention_heads, cfg.num_key_value_heads
        self.D = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.HQ
        # subhadipmitra@, 2027-01-02: the frequencies are read from the model, not rebuilt
        # from rope_theta. Llama 3.1 scales its slow frequencies down by 8 (rope_type
        # "llama3"); tables from the plain formula cost 0.3% perplexity over 1,024 tokens
        # and broke the model at 32,768, where the prefix is written with the real ones.
        # The kernels take tables as an input, so a scaled embedding needs nothing from them.
        rotary = self.body.rotary_emb
        if getattr(rotary, "attention_scaling", 1.0) != 1.0:
            raise ValueError("rotary embeddings that also scale cos and sin are not handled here")
        self.inv_freq = rotary.inv_freq.detach().double().cpu()
        self.rope = (cfg.rope_scaling or {}).get("rope_type", "default") if hasattr(cfg, "rope_scaling") else "default"

    def step(self, tokens: torch.Tensor, t: int, attention, clock: Clock) -> torch.Tensor:
        """One decode step for B sequences at position t. Returns logits (B, vocab)."""
        clock.start()
        attention.begin(t, tokens.shape[0])
        return self.forward(tokens, attention, clock)

    def forward(self, tokens: torch.Tensor, attention, clock: Clock) -> torch.Tensor:
        """The GPU work of a step, after `attention.begin`. What a CUDA graph captures."""
        B = tokens.shape[0]
        x = self.body.embed_tokens(tokens)
        for i, layer in enumerate(self.layers):
            a = layer.self_attn
            y = layer.input_layernorm(x)
            q = a.q_proj(y).view(B, self.HQ, self.D)
            k = a.k_proj(y).view(B, self.HK, self.D)
            v = a.v_proj(y).view(B, self.HK, self.D)
            clock.lap("other")
            out = attention.attend(i, q, k, v, clock)
            x = x + a.o_proj(out.reshape(B, self.HQ * self.D).to(x.dtype))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        logits = self.model.lm_head(self.body.norm(x))
        clock.lap("other")
        return logits

    def tokens(self) -> torch.Tensor:
        from datasets import load_dataset
        text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"])
        return self.tokenizer(text, return_tensors="pt").input_ids[0]

    def prefill(self, ids: torch.Tensor, n: int, chunk: int = 2048):
        """The model's own forward pass over one sequence of T + 1 tokens.

        Returns K and V of the first n tokens per layer, each (kv_heads, n, D), and the
        model's own loss on every one of the T predicted tokens: the reference for what
        is decoded after the prefix.
        """
        from transformers import DynamicCache
        cache, nll, T = DynamicCache(), [], ids.shape[0] - 1
        for s in range(0, T, chunk):
            out = self.model(input_ids=ids[None, s:min(s + chunk, T)], past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            logp = torch.log_softmax(out.logits[0].float(), dim=-1)
            nll.append(-logp.gather(1, ids[s + 1:min(s + chunk, T) + 1, None])[:, 0].cpu())
        kv = []
        for i in range(len(self.layers)):
            k, v = ((cache.layers[i].keys, cache.layers[i].values) if hasattr(cache, "layers")
                    else (cache.key_cache[i], cache.value_cache[i]))
            kv.append((k[0, :, :n], v[0, :, :n]))
        return kv, torch.cat(nll)


def make_attention(backend: str, fmt: str, dec: Decoder, B: int, capacity: int, cos, sin, kv_dtype: torch.dtype):
    layers = len(dec.layers)
    if backend == "torch":
        k = [torch.zeros(B, dec.HK, capacity, dec.D, dtype=kv_dtype, device=dec.device) for _ in range(layers)]
        v = [torch.zeros_like(x) for x in k]
        return TorchAttention(k, v, cos, sin)
    cache = PagedCache(fmt, layers, B, capacity, dec.HK, dec.D, dec.device)
    return (KernelAttention if backend == "kernel" else ReferenceAttention)(cache, cos, sin)


def kernel_attention(args: argparse.Namespace):
    return GraphKernelAttention if args.graph else KernelAttention


def usable_formats(names: List[str], D: int) -> List[str]:
    return [f for f in names if D >= 2 * FORMATS[f][1]]


@torch.no_grad()
def run_windows(dec: Decoder, args: argparse.Namespace) -> dict:
    ids = dec.tokens()
    W, half = args.window, args.window // 2
    cos, sin = cos_sin(W, dec.inv_freq, dec.device)
    runs = [("torch", "fp16")] + [(args.backend, f) for f in usable_formats(args.formats, dec.D)]
    stats = {f"{b}:{f}": dict(nll=0.0, agree=0, kl=0.0) for b, f in runs}
    base_nll, scored, t0 = 0.0, 0, time.time()
    off = Clock(dec.device, False)
    for w0 in range(0, args.windows, args.batch):
        x = torch.stack([ids[w * half: w * half + W] for w in range(w0, min(w0 + args.batch, args.windows))]).to(dec.device)
        target = x[:, half:]
        # The model's own forward pass over the whole window: the reference.
        base = torch.log_softmax(dec.model(x).logits[:, half - 1:-1].float(), dim=-1)
        base_nll += -base.gather(2, target[..., None]).sum().item()
        scored += target.numel()
        for backend, fmt in runs:
            attention = make_attention(backend, fmt, dec, x.shape[0], W, cos, sin, args.kv_dtype)
            s = stats[f"{backend}:{fmt}"]
            for t in range(W - 1):
                logits = dec.step(x[:, t], t, attention, off)
                if t >= half - 1:
                    j = t - (half - 1)
                    logp = torch.log_softmax(logits.float(), dim=-1)
                    s["nll"] += -logp.gather(1, target[:, j, None]).sum().item()
                    s["agree"] += (logp.argmax(-1) == base[:, j].argmax(-1)).sum().item()
                    s["kl"] += (base[:, j].exp() * (base[:, j] - logp)).sum().item()
            del attention
            print(f"  windows {w0}-{w0 + x.shape[0] - 1} {backend}:{fmt} {time.time() - t0:.0f}s", flush=True)
    ref = math.exp(base_nll / scored)
    print(f"\n{'run':20s} {'ppl':>10s} {'vs model':>9s} {'top-1 same':>11s} {'KL nats':>9s}   "
          f"scored tokens={scored}, model's own forward pass ppl={ref:.3f}")
    results = {"model": dict(ppl=ref)}
    for name, s in stats.items():
        ppl = math.exp(min(s["nll"] / scored, 50))
        results[name] = dict(ppl=ppl, ratio=ppl / ref, top1=s["agree"] / scored, kl=s["kl"] / scored)
        print(f"{name:20s} {ppl:10.3f} {ppl / ref:8.3f}x {100 * s['agree'] / scored:10.1f}% {s['kl'] / scored:9.4f}")
    return dict(scored_tokens=scored, results=results)


@torch.no_grad()
def capture(dec: Decoder, attention: GraphKernelAttention, ids: torch.Tensor, t0: int, off: Clock,
            check_steps: int = 40):
    """Capture a decode step as a CUDA graph. Returns (step function, how it compares with the eager loops).

    The comparison covers `check_steps` consecutive steps, so it crosses cache blocks: against
    the ordinary loop, and against the graph's own step run eagerly.
    """
    B = ids.shape[0]
    tokens = ids[:, t0].clone()

    def static_step(t: int) -> torch.Tensor:
        tokens.copy_(ids[:, t])
        attention.begin(t, B)
        return dec.forward(tokens, attention, off)

    # Decoding the same tokens again rewrites the same slots, so the runs do not disturb each other.
    ordinary = KernelAttention(attention.cache, attention.cos, attention.sin)
    steps = range(t0, t0 + check_steps)
    loop = [dec.step(ids[:, t], t, ordinary, off).float().cpu() for t in steps]
    # subhadipmitra@, 2027-01-01: autotuning times many configs on the first call for a key,
    # which a graph must not contain. Tune eagerly, then check that the capture added no key.
    eager = [static_step(t).float().cpu() for t in steps]
    tuned = tuning_keys()
    static_step(t0)
    sync(dec.device)
    if tuning_keys() != tuned:
        raise RuntimeError("autotuning had not settled before the capture")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits = dec.forward(tokens, attention, off)
    if tuning_keys() != tuned:
        raise RuntimeError("a kernel was autotuned inside the graph")

    def step(t: int) -> torch.Tensor:
        tokens.copy_(ids[:, t])
        attention.begin(t, ids.shape[0])
        graph.replay()
        return logits

    replayed = [step(t).float().cpu() for t in steps]

    def compare(other: List[torch.Tensor]) -> dict:
        return dict(max_logit_diff=max((a - b).abs().max().item() for a, b in zip(replayed, other)),
                    top1_same=sum((a.argmax(-1) == b.argmax(-1)).sum().item() for a, b in zip(replayed, other))
                    / (B * check_steps))

    check = dict(steps=check_steps, first=t0, blocks_crossed=(t0 + check_steps - 1) // BLOCK_SIZE - t0 // BLOCK_SIZE,
                 vs_loop=compare(loop), vs_eager_static=compare(eager),
                 loop_vs_eager_static=max((a - b).abs().max().item() for a, b in zip(loop, eager)),
                 tuned_keys={k: len(v) for k, v in tuned.items()})
    print(f"  graph check: {check}", flush=True)
    return step, check


def tuning_keys() -> Dict[str, List[str]]:
    """The keys every autotuned kernel of the step has settled so far."""
    out = {}
    for module in ("triton_kernels.decode_attention", "triton_kernels.rope"):
        for name, f in vars(sys.modules[module]).items():
            if hasattr(f, "configs") and hasattr(f, "cache"):
                out[name] = sorted(str(k) for k in f.cache)
    return out


@torch.no_grad()
def decode(dec: Decoder, attention, ids: torch.Tensor, t0: int, t1: int, warmup: int, profile: int) -> dict:
    """Decode positions [t0, t1) of every sequence, teacher forced, and time each step."""
    off = Clock(dec.device, False)
    times, nll, top = [], [], []
    step, graph_check = lambda t: dec.step(ids[:, t], t, attention, off), None
    if isinstance(attention, GraphKernelAttention):
        step, graph_check = capture(dec, attention, ids, t0, off)
    for t in range(t0, t1):
        sync(dec.device)
        start = time.perf_counter()
        logits = step(t)
        sync(dec.device)
        times.append(time.perf_counter() - start)
        logp = torch.log_softmax(logits.float(), dim=-1)
        nll.append(-logp.gather(1, ids[:, t + 1, None])[:, 0].cpu())
        top.append(logp.argmax(-1).cpu())
    # subhadipmitra@, 2027-01-02: the split of a step is taken in a second pass over the
    # first steps again. A step rewrites its own slot with the same bytes, so repeating it
    # changes nothing, and the device syncs the split needs stay out of the times above.
    clock = Clock(dec.device, True)
    for t in range(t0, t0 + profile):
        dec.step(ids[:, t], t, attention, clock)
    timed = sorted(times[warmup:])
    nll = torch.stack(nll)
    return dict(
        ms_median=1e3 * timed[len(timed) // 2], ms_mean=1e3 * sum(timed) / len(timed),
        ms_p10=1e3 * timed[len(timed) // 10], ms_p90=1e3 * timed[(9 * len(timed)) // 10],
        split_ms={k: 1e3 * v / max(profile, 1) for k, v in clock.total.items()},
        ppl=math.exp(min(nll.double().mean().item(), 50)),
        graph_check=graph_check, nll=nll.tolist(), top=torch.stack(top).tolist(), step_ms=[1e3 * x for x in times],
    )


@torch.no_grad()
def run_long(dec: Decoder, args: argparse.Namespace) -> dict:
    stream = dec.tokens()
    T_max, B_max, N = max(args.contexts), max(args.batches), args.steps
    stride = min(T_max + 1, (stream.shape[0] - T_max - 1) // max(B_max - 1, 1))
    ids = torch.stack([stream[b * stride: b * stride + T_max + 1] for b in range(B_max)]).to(dec.device)
    cos, sin = cos_sin(T_max, dec.inv_freq, dec.device)
    layers, HK, D = len(dec.layers), dec.HK, dec.D
    torch_run = args.backend == "torch"

    # The prefix of every sequence, from the model's own forward pass, in FP16.
    if torch_run:
        master = make_attention("torch", "fp16", dec, B_max, T_max, cos, sin, args.kv_dtype)
    else:
        master = PagedCache("fp16", layers, B_max, T_max, HK, D, dec.device)
    t0, own = time.time(), []
    for b in range(B_max):
        kv, nll = dec.prefill(ids[b], T_max - N)
        own.append(nll)
        for i, (k, v) in enumerate(kv):
            if torch_run:
                master.k[i][b, :, :k.shape[1]] = k.to(args.kv_dtype)
                master.v[i][b, :, :v.shape[1]] = v.to(args.kv_dtype)
            else:
                master.write_prefix(i, b, k.to(torch.float16), v.to(torch.float16))
        del kv
        print(f"  prefilled sequence {b} to {T_max - N} tokens, {time.time() - t0:.0f}s", flush=True)
    own = torch.stack(own).double()

    if not torch_run:
        if args.backend == "kernel":
            from triton_kernels.decode_attention import quantize_kv as quantize
        else:
            from reference.decode_attention_reference import quantize_kv_reference as quantize
        Attention = kernel_attention(args) if args.backend == "kernel" else ReferenceAttention
    formats = ["fp16"] if torch_run else usable_formats(args.formats, D)
    results = []
    # subhadipmitra@, 2027-01-02: longest context first. An FP16 run decodes into the
    # shared prefix cache, past the tokens it started from; every later run is shorter and
    # only reads tokens before that point.
    for T in sorted(args.contexts, reverse=True):
        for B in args.batches:
            for fmt in formats:
                if torch_run:
                    k = [x[:B, :, :T] if x[:B, :, :T].is_contiguous() else x[:B, :, :T].contiguous() for x in master.k]
                    v = [x[:B, :, :T] if x[:B, :, :T].is_contiguous() else x[:B, :, :T].contiguous() for x in master.v]
                    attention = TorchAttention(k, v, cos, sin)
                elif fmt == "fp16":
                    attention = Attention(PagedCache(fmt, layers, B, T_max, HK, D, dec.device, share=master), cos, sin)
                else:
                    cache = PagedCache(fmt, layers, B, T, HK, D, dec.device)
                    cache.load(master, T - N, quantize)
                    attention = Attention(cache, cos, sin)
                r = decode(dec, attention, ids[:B], T - N, T, args.warmup, args.profile)
                k_bits, band, v_bits = FORMATS[fmt]
                r.update(backend=args.backend, format=fmt, context=T, batch=B,
                         model_ppl=math.exp(own[:B, T - N:T].mean().item()),
                         kv_bytes=layers * HK * B * T * (row_bytes(D, k_bits, band) + row_bytes(D, v_bits)))
                results.append(r)
                s = r["split_ms"]
                print(f"  T={T:6d} B={B} {args.backend}:{fmt:7s} {r['ms_median']:8.2f} ms/step "
                      f"({B / r['ms_median'] * 1e3:7.1f} tok/s)  append {s['append']:6.2f}  attention {s['attention']:6.2f}  "
                      f"other {s['other']:6.2f}  ppl {r['ppl']:.3f} (model {r['model_ppl']:.3f})  "
                      f"KV {r['kv_bytes'] / 2 ** 30:6.2f} GiB", flush=True)
                # subhadipmitra@, 2027-01-02: `cache` must go too. Left alive, it stays allocated
                # next to the following format's cache and runs an 80 GB GPU out of memory.
                attention = cache = None
                if dec.device.type == "cuda":
                    torch.cuda.empty_cache()
    return dict(results=results, decoded_steps=N, warmup=args.warmup)


@torch.no_grad()
def run_capacity(dec: Decoder, args: argparse.Namespace) -> dict:
    stream = dec.tokens()
    T, N, layers, HK, D = args.contexts[0], args.steps, len(dec.layers), dec.HK, dec.D
    distinct = args.distinct
    stride = min(T + 1, (stream.shape[0] - T - 1) // max(distinct - 1, 1))
    ids = torch.stack([stream[m * stride: m * stride + T + 1] for m in range(distinct)]).to(dec.device)
    cos, sin = cos_sin(T, dec.inv_freq, dec.device)

    # subhadipmitra@, 2027-01-02: the prefix is kept in host memory, and only a few distinct
    # sequences of it. The GPU then holds the model and the cache under test and nothing
    # else, which is the point of the experiment; a batch repeats the distinct sequences.
    master = PagedCache("fp16", layers, distinct, T, HK, D, torch.device("cpu"))
    t0, own = time.time(), []
    for m in range(distinct):
        kv, nll = dec.prefill(ids[m], T - N)
        own.append(nll)
        for i, (k, v) in enumerate(kv):
            master.write_prefix(i, m, k.to(torch.float16).cpu(), v.to(torch.float16).cpu())
        del kv
        print(f"  prefilled sequence {m} to {T - N} tokens, {time.time() - t0:.0f}s", flush=True)
    own = torch.stack(own).double()
    if dec.device.type == "cuda":
        torch.cuda.empty_cache()

    if args.backend == "kernel":
        from triton_kernels.decode_attention import quantize_kv as quantize
    else:
        from reference.decode_attention_reference import quantize_kv_reference as quantize
    results = []
    for fmt in ["fp16"] if args.backend == "torch" else usable_formats(args.formats, D):
        k_bits, band, v_bits = FORMATS[fmt]
        per_sequence = layers * HK * T * (row_bytes(D, k_bits, band) + row_bytes(D, v_bits))
        B = min(args.max_batch, int(args.kv_gib * 2 ** 30 // per_sequence))
        r = dict(backend=args.backend, format=fmt, context=T, batch=B, kv_bytes=B * per_sequence,
                 model_ppl=math.exp(own[torch.arange(B) % distinct, T - N:T].mean().item()))
        if dec.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            if args.backend == "torch":
                k = [torch.zeros(B, HK, T, D, dtype=args.kv_dtype, device=dec.device) for _ in range(layers)]
                v = [torch.zeros_like(x) for x in k]
                for i in range(layers):
                    for b in range(B):
                        k[i][b, :, :T - N] = master.rows(master.k[i], b % distinct, T - N).transpose(0, 1)
                        v[i][b, :, :T - N] = master.rows(master.v[i], b % distinct, T - N).transpose(0, 1)
                attention = TorchAttention(k, v, cos, sin)
                r["allocated_kv_bytes"] = sum(x.numel() * x.element_size() for x in k + v)
            else:
                cache = PagedCache(fmt, layers, B, T, HK, D, dec.device)
                cache.fill(master, T - N, quantize)
                attention = (kernel_attention(args) if args.backend == "kernel" else ReferenceAttention)(cache, cos, sin)
                r["allocated_kv_bytes"] = cache.nbytes()
            r.update(decode(dec, attention, ids[torch.arange(B) % distinct], T - N, T, args.warmup, args.profile))
            s = r["split_ms"]
            print(f"  T={T:6d} {args.backend}:{fmt:7s} B={B:3d} {r['ms_median']:8.2f} ms/step "
                  f"({B / r['ms_median'] * 1e3:7.1f} tok/s)  append {s['append']:6.2f}  attention {s['attention']:6.2f}  "
                  f"other {s['other']:6.2f}  ppl {r['ppl']:.3f} (model {r['model_ppl']:.3f})  "
                  f"KV {r['allocated_kv_bytes'] / 2 ** 30:6.2f} GiB", flush=True)
        except torch.OutOfMemoryError as e:
            r["error"] = str(e)[:200]
            print(f"  T={T:6d} {args.backend}:{fmt:7s} B={B:3d} out of memory", flush=True)
        if dec.device.type == "cuda":
            r["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        results.append(r)
        attention = cache = k = v = None
        if dec.device.type == "cuda":
            torch.cuda.empty_cache()
    return dict(results=results, decoded_steps=N, warmup=args.warmup, kv_gib=args.kv_gib, distinct=distinct)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", choices=["windows", "long", "capacity"])
    p.add_argument("--model", required=True)
    p.add_argument("--backend", default="kernel", choices=["kernel", "torch", "reference"])
    p.add_argument("--formats", default=DEFAULT_FORMATS, type=lambda s: s.split(","),
                   help="cache formats, of: " + ", ".join(FORMATS))
    p.add_argument("--dtype", default="float16", help="dtype of the model weights")
    p.add_argument("--kv-dtype", default="float16", type=lambda s: getattr(torch, s),
                   help="dtype of the torch baseline's cache (the kernels' FP cache is FP16)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p.add_argument("--windows", type=int, default=30)
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--batch", type=int, default=8, help="windows decoded together")
    p.add_argument("--contexts", default=[4096, 16384, 32768], type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--batches", default=[8, 1], type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--steps", type=int, default=256, help="tokens decoded at the end of each context")
    p.add_argument("--warmup", type=int, default=32, help="decoded steps left out of the times")
    p.add_argument("--profile", type=int, default=32, help="steps in the pass that splits the time")
    p.add_argument("--kv-gib", type=float, default=52.0, help="capacity: bytes of KV cache each format may use")
    p.add_argument("--max-batch", type=int, default=256, help="capacity: upper bound on the sequences")
    p.add_argument("--distinct", type=int, default=4, help="capacity: distinct sequences a batch repeats")
    p.add_argument("--graph", action="store_true",
                   help="long and capacity: replay each step as a CUDA graph, to take Python out of it")
    args = p.parse_args()
    if args.graph and (args.backend != "kernel" or args.experiment == "windows"):
        p.error("--graph needs --backend kernel and the long or capacity experiment")

    device = torch.device(args.device)
    dec = Decoder(args.model, getattr(torch, args.dtype), device)
    print(f"model={args.model} layers={len(dec.layers)} q_heads={dec.HQ} kv_heads={dec.HK} head_dim={dec.D} "
          f"rope={dec.rope} dtype={args.dtype} backend={args.backend} torch={torch.__version__}", flush=True)
    out = {"windows": run_windows, "long": run_long, "capacity": run_capacity}[args.experiment](dec, args)
    meta = {k: (str(v) if isinstance(v, torch.dtype) else v) for k, v in vars(args).items()}
    meta.update(layers=len(dec.layers), q_heads=dec.HQ, kv_heads=dec.HK, head_dim=dec.D, rope=dec.rope,
                torch=torch.__version__)
    if args.backend == "kernel":
        import triton
        meta["triton"] = triton.__version__
    if device.type == "cuda":
        meta.update(gpu=torch.cuda.get_device_name(0), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
    with open(args.out, "w") as f:
        json.dump(dict(args=meta, **out), f, indent=1)


if __name__ == "__main__":
    main()
