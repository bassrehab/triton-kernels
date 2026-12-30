{
  description = "Decode attention over a paged KV cache - portable Triton kernel (torch-noarch)";

  # Current kernel-builder toolchain (genKernelFlakeOutputs). No pinned flake.lock so the
  # build resolves the cached toolchain; see hub/moe-dispatch for why.
  inputs = {
    kernel-builder.url = "github:huggingface/kernels";
  };

  outputs =
    {
      self,
      kernel-builder,
    }:
    kernel-builder.lib.genKernelFlakeOutputs {
      inherit self;
      path = ./.;
    };
}
