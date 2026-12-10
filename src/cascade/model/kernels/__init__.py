"""Optional fast GPU paths of `cascade.model`, by primitive.

- `conv`: stencil convolutions. `pointwise`: 1x1 maps with fused prologues and epilogues.
- `norm`: BatchNorm fused with the activation or the residual. `tail`: the pool and the GRU.
- `integer`: the bit-exact integer decoder. `optim`: the fused Muon update.
- `fused`: the rapids training forward on these primitives. `runtime`: the NVRTC loader and
  device queries. `triton_util`: the helpers of the Triton kernels.

The PyTorch code of `cascade.model` is the reference for every kernel. Each package has entry
functions that take the arguments of the reference code. An entry runs its kernel, or returns
None where the kernel does not run: without Triton, on the CPU, without `runtime.available`, or
past the kernel's limits of shape, dtype and mode. On None the caller runs the reference.

TRITON is True when Triton is installed. The Triton kernel modules import it at import time.
"""

import importlib.util

TRITON = importlib.util.find_spec("triton") is not None

from cascade.model.kernels import conv, fused, integer, norm, optim, pointwise, runtime, tail

__all__ = ["TRITON", "conv", "fused", "integer", "norm", "optim", "pointwise", "runtime", "tail"]
