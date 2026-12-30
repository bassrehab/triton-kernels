"""
triton-kernels: High-performance GPU kernels for LLM inference using OpenAI Triton.

This package provides fused and optimized kernels for common transformer operations.
"""

__version__ = "0.1.0"

# RMSNorm kernels
from triton_kernels.rmsnorm import (
    rmsnorm,
    rmsnorm_torch,
    rmsnorm_residual_fused,
    rmsnorm_residual_torch,
    TritonRMSNorm,
)

# SwiGLU kernels
from triton_kernels.swiglu import (
    swiglu_fused,
    swiglu_torch,
    SwiGLU,
)

# Quantization utilities
from triton_kernels.quantization import (
    quantize_symmetric,
    dequantize,
    quantize_weight_per_channel,
    calculate_quantization_error,
    QuantizedLinear,
)

# INT8 GEMM
from triton_kernels.quantized_matmul import (
    int8_gemm,
    int8_gemm_torch,
    Int8Linear,
)

# MoE Dispatch
from triton_kernels.moe import (
    moe_router,
    moe_router_torch,
    permute_tokens,
    unpermute_tokens,
    grouped_gemm,
    expert_ffn_triton,
    expert_ffn_torch,
    fused_moe_forward,
    fused_expert_ffn,
)

# W4A16 GEMM (4-bit weight-only)
from triton_kernels.w4a16 import (
    w4a16_gemm,
    quantize_weight_int4_grouped,
    pack_int4,
)

# RoPE (rotary position embedding), with fused KV-cache append
from triton_kernels.rope import (
    rope,
    rope_kv_append,
    rope_cos_sin,
)

# Decode attention over a paged KV cache
from triton_kernels.decode_attention import decode_attention, quantize_kv

__all__ = [
    # RMSNorm
    "rmsnorm",
    "rmsnorm_torch",
    "rmsnorm_residual_fused",
    "rmsnorm_residual_torch",
    "TritonRMSNorm",
    # SwiGLU
    "swiglu_fused",
    "swiglu_torch",
    "SwiGLU",
    # Quantization
    "quantize_symmetric",
    "dequantize",
    "quantize_weight_per_channel",
    "calculate_quantization_error",
    "QuantizedLinear",
    # INT8 GEMM
    "int8_gemm",
    "int8_gemm_torch",
    "Int8Linear",
    # MoE Dispatch
    "moe_router",
    "moe_router_torch",
    "permute_tokens",
    "unpermute_tokens",
    "grouped_gemm",
    "expert_ffn_triton",
    "expert_ffn_torch",
    "fused_moe_forward",
    "fused_expert_ffn",
    # W4A16 GEMM
    "w4a16_gemm",
    "quantize_weight_int4_grouped",
    "pack_int4",
    # RoPE
    "rope",
    "rope_kv_append",
    "rope_cos_sin",
    # Decode attention
    "decode_attention",
    "quantize_kv",
]
