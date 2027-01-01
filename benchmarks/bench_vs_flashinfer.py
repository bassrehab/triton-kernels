"""Time one decode-attention call against FlashInfer's paged decode attention.

Both sides read the same values from the same scattered pages of 16 tokens and are timed
by the same function. FlashInfer runs in FP16 and BF16, with and without tensor cores, and
every combination is reported. Its `plan()` serves every layer of a decode step, so it is
timed by itself and two figures are given: the call alone, and the call plus its share of
the plan (`--layers`, 32 for Llama-3.1-8B).

    pip install flashinfer-python
    python benchmarks/bench_vs_flashinfer.py --out vs_flashinfer.json
"""
import argparse
import json
import time

import torch
import triton
import triton.testing

from benchmarks.bench_decode_attention import BLOCK_SIZE, SHAPES, make_case, quantize_cache
from triton_kernels.decode_attention import decode_attention

# (label, K bits, V bits, V tokens last)
FORMATS = [("FP16", 0, 0, False), ("K8 V8", 8, 8, False), ("K8 V8 last", 8, 8, True),
           ("K8 V4", 8, 4, False), ("K8 V4 last", 8, 4, True)]


def bench_flashinfer(q, k_cache, v_cache, table, L: int, dtype: torch.dtype, tensor_cores: bool):
    """(call ms, plan ms, output) of FlashInfer's paged decode on this data."""
    import flashinfer
    B, HQ, D = q.shape
    HK, blocks = k_cache.shape[2], table.shape[1]
    dev = q.device
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=dev), kv_layout="NHD",
        use_tensor_cores=tensor_cores)
    indptr = torch.arange(B + 1, dtype=torch.int32, device=dev) * blocks
    indices = table.reshape(-1).to(torch.int32)
    last = torch.full((B,), L - (blocks - 1) * BLOCK_SIZE, dtype=torch.int32, device=dev)
    q, kv = q.to(dtype), (k_cache.to(dtype), v_cache.to(dtype))

    def plan():
        wrapper.plan(indptr, indices, last, HQ, HK, D, BLOCK_SIZE, q_data_type=dtype, kv_data_type=dtype)

    plan()
    out = wrapper.run(q, kv)                    # compiles on first use
    times = []
    for _ in range(20):
        torch.cuda.synchronize()
        t = time.perf_counter()
        plan()
        torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - t))
    ms = triton.testing.do_bench(lambda: wrapper.run(q, kv))
    return ms, sorted(times)[len(times) // 2], out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shapes", nargs="*", default=["llama3-8b"], choices=list(SHAPES))
    p.add_argument("--contexts", default="8192,32768,131072")
    p.add_argument("--batches", default="1,8")
    p.add_argument("--layers", type=int, default=32, help="layers one FlashInfer plan serves")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    import flashinfer
    meta = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, triton=triton.__version__,
                flashinfer=flashinfer.__version__, block_size=BLOCK_SIZE, args=vars(args))
    print(meta, flush=True)
    rows = []
    for shape in args.shapes:
        HQ, HK, D = SHAPES[shape]
        for B in (int(x) for x in args.batches.split(",")):
            for L in (int(x) for x in args.contexts.split(",")):
                q, k, v, table, lens = make_case(B, HQ, HK, D, L, "scattered")
                case = dict(shape=shape, batch=B, context=L)
                ref = decode_attention(q, k, v, table, lens, max_seq_len=L)
                for dtype in (torch.float16, torch.bfloat16):
                    for cores in (True, False):
                        name = f"FlashInfer {str(dtype)[6:]} {'tensor cores' if cores else 'no tensor cores'}"
                        try:
                            ms, plan_ms, out = bench_flashinfer(q, k, v, table, L, dtype, cores)
                            row = dict(case, kernel=name, ms=ms, plan_ms=plan_ms,
                                       ms_with_plan_share=ms + plan_ms / args.layers,
                                       max_diff=(out.float() - ref.float()).abs().max().item())
                        except Exception as e:     # a configuration it cannot run is a result too
                            row = dict(case, kernel=name, error=repr(e)[:300])
                        rows.append(row)
                        print(row, flush=True)
                        torch.cuda.empty_cache()
                for label, kb, vb, last in FORMATS:
                    kc, kq = (k, None) if kb == 0 else quantize_cache(k.clone(), kb)[:2]
                    vc, vq = (v, None) if vb == 0 else quantize_cache(v.clone(), vb)[:2]
                    if last:
                        vc = vc.permute(0, 2, 3, 1).contiguous()
                    ms = triton.testing.do_bench(lambda: decode_attention(
                        q, kc, vc, table, lens, max_seq_len=L, k_qparams=kq, v_qparams=vq, v_tokens_last=last))
                    rows.append(dict(case, kernel=f"ours {label}", ms=ms))
                    print(rows[-1], flush=True)
                    del kc, kq, vc, vq
                del q, k, v, table, lens, ref
                torch.cuda.empty_cache()
    with open(args.out, "w") as f:
        json.dump(dict(meta=meta, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
