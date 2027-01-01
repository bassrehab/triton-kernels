"""Steady-state decode tokens per second of a serving engine at a fixed amount of KV cache.

The counterpart of `bench_decode_in_model.py capacity` for vLLM and SGLang: the same model,
context and bytes of cache. As many sequences as the engine's own cache can hold decode
together, and only the time in which all of them are decoding counts; prefill is excluded.

Not the same thing as our loop: an engine also schedules, samples and returns tokens.

    python benchmarks/bench_engine_decode.py vllm --model meta-llama/Llama-3.1-8B --out vllm.json
    python benchmarks/bench_engine_decode.py vllm --kv-cache-dtype int8_per_token_head ...
    python benchmarks/bench_engine_decode.py sglang --model meta-llama/Llama-3.1-8B --out sglang.json
"""
import argparse
import asyncio
import json
import time
from typing import Dict, List, Tuple

BLOCK_SIZE = 16


def prompts(model: str, n: int, length: int, distinct: int = 4) -> List[List[int]]:
    """n prompts of `length` WikiText-2 tokens, repeating a few distinct ones as our harness does."""
    from datasets import load_dataset
    from transformers import AutoTokenizer
    text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = AutoTokenizer.from_pretrained(model)(text).input_ids
    stride = min(length, (len(ids) - length) // (distinct - 1))
    return [ids[(i % distinct) * stride:(i % distinct) * stride + length] for i in range(n)]


def steady(events: List[Tuple[float, Dict[int, int]]], n: int, warmup: int) -> dict:
    """Throughput over the window in which all n sequences have started and none has finished.

    `events` holds (time, tokens generated so far by sequence). The first `warmup` tokens
    after the last sequence starts are dropped.
    """
    last = max(events[-1][1].values())
    window = [(t, c) for t, c in events if len(c) == n and min(c.values()) > warmup and max(c.values()) < last]
    if len(window) < 10:
        return dict(error=f"only {len(window)} updates with all {n} sequences decoding")
    (t0, c0), (t1, c1) = window[0], window[-1]
    tokens = sum(c1.values()) - sum(c0.values())
    gaps = sorted(b[0] - a[0] for a, b in zip(window, window[1:]))
    return dict(tok_s=tokens / (t1 - t0), window_s=t1 - t0, window_tokens=tokens, updates=len(window),
                ms_per_step=1e3 * (t1 - t0) * n / tokens, ms_median_gap=1e3 * gaps[len(gaps) // 2])


def run_vllm(args) -> dict:
    import vllm
    from vllm import LLM, SamplingParams
    kw = dict(json.loads(args.engine_args))
    if args.kv_cache_dtype != "auto":
        kw["kv_cache_dtype"] = args.kv_cache_dtype
    if args.attention_backend:
        kw["attention_backend"] = args.attention_backend
    flags = dict(model=args.model, dtype="float16", max_model_len=args.context, block_size=BLOCK_SIZE,
                 kv_cache_memory_bytes=int(args.kv_gib * 2 ** 30), enable_prefix_caching=False,
                 max_num_seqs=256, max_num_batched_tokens=args.context, disable_log_stats=False, seed=0, **kw)
    llm = LLM(**flags)
    blocks = llm.llm_engine.vllm_config.cache_config.num_gpu_blocks
    total = args.context - 2 * BLOCK_SIZE              # room for the engine's own look-ahead
    # vLLM keeps one block back, so count what a sequence really uses and not the full context.
    # Some cache formats raise the block size (TurboQuant to 32 tokens): --block-tokens.
    n = min(args.max_seqs, (blocks - 1) // -(-total // args.block_tokens))
    if args.sequences:
        n = args.sequences
    P = total - args.steps
    eng = llm.llm_engine
    sp = SamplingParams(temperature=0, max_tokens=args.steps, ignore_eos=True, detokenize=False)
    for i, ids in enumerate(prompts(args.model, n, P)):
        eng.add_request(str(i), {"prompt_token_ids": ids}, sp)
    counts: Dict[int, int] = {}
    events = []
    t_start = time.perf_counter()
    while eng.has_unfinished_requests():
        outs = eng.step()
        t = time.perf_counter()
        for o in outs:
            counts[int(o.request_id.split("-")[0])] = len(o.outputs[0].token_ids)
        if outs:
            events.append((t - t_start, dict(counts)))
    preempt = None
    try:
        preempt = [m.value for m in llm.get_metrics() if "preempt" in m.name and hasattr(m, "value")]
    except Exception as e:
        preempt = repr(e)[:100]
    return dict(engine="vllm", version=vllm.__version__, flags=flags, num_gpu_blocks=blocks, sequences=n,
                prompt_tokens=P, block_tokens=args.block_tokens, preemptions=preempt, **steady(events, n, args.warmup))


def run_sglang(args) -> dict:
    import sglang
    flags = dict(model_path=args.model, dtype="float16", context_length=args.context, disable_radix_cache=True,
                 max_total_tokens=int(args.kv_gib * 2 ** 30) // args.kv_bytes_per_token, max_running_requests=256,
                 # Prefill is not measured, and its CUDA graphs do not fit beside 56 GiB of cache on an
                 # 80 GB GPU. The decode graphs stay on.
                 disable_prefill_cuda_graph=True, chunked_prefill_size=4096, stream_interval=1, skip_tokenizer_init=True, random_seed=0,
                 mem_fraction_static=args.mem_fraction, **json.loads(args.engine_args))
    llm = sglang.Engine(**flags)
    info = llm.get_server_info()
    n = args.sequences or flags["max_total_tokens"] // args.context
    total = args.context - 2 * BLOCK_SIZE
    P = total - args.steps
    counts: Dict[int, int] = {}
    events = []
    t_start = time.perf_counter()

    async def one(i: int, ids: List[int]) -> None:
        stream = await llm.async_generate(input_ids=ids, stream=True, sampling_params=dict(
            temperature=0, max_new_tokens=args.steps, ignore_eos=True))
        async for chunk in stream:
            counts[i] = chunk["meta_info"]["completion_tokens"]
            events.append((time.perf_counter() - t_start, dict(counts)))

    async def everything() -> None:
        await asyncio.gather(*(one(i, ids) for i, ids in enumerate(prompts(args.model, n, P))))

    asyncio.get_event_loop().run_until_complete(everything())
    out = dict(engine="sglang", version=sglang.__version__, flags=flags, sequences=n, prompt_tokens=P,
               max_total_num_tokens=info.get("max_total_num_tokens"), **steady(events, n, args.warmup))
    llm.shutdown()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("engine", choices=["vllm", "sglang"])
    p.add_argument("--model", required=True)
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--kv-gib", type=float, default=56)
    p.add_argument("--kv-bytes-per-token", type=int, default=2 ** 17, help="FP16 Llama-3.1-8B; SGLang sizes in tokens")
    p.add_argument("--kv-cache-dtype", default="auto")
    p.add_argument("--attention-backend", default="")
    p.add_argument("--engine-args", default="{}", help="more engine arguments, as JSON")
    p.add_argument("--mem-fraction", type=float, default=0.93)
    p.add_argument("--sequences", type=int, default=0, help="0: as many as the cache holds at full context")
    p.add_argument("--block-tokens", type=int, default=BLOCK_SIZE,
                   help="tokens the engine really keeps per cache block; compare with the size it logs")
    p.add_argument("--max-seqs", type=int, default=256)
    p.add_argument("--steps", type=int, default=448)
    p.add_argument("--warmup", type=int, default=32)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    import torch
    r = (run_vllm if args.engine == "vllm" else run_sglang)(args)
    r.update(torch=torch.__version__, gpu=torch.cuda.get_device_name(0), args=vars(args))
    print({k: v for k, v in r.items() if k not in ("flags", "args")}, flush=True)
    with open(args.out, "w") as f:
        json.dump(r, f, indent=1, default=str)


if __name__ == "__main__":
    main()
