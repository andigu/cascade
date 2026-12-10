"""BatchNorm on CUDA.

- `bn_act(y, norm, act)` and `residual_bn(x, m, gamma, norm, out_dtype)` (`batchnorm`, Triton):
  a training-mode BatchNorm1d fused with SiLU or with the residual sum. Each returns None where
  the kernels do not run.
- `post_norm` and `glue` (CUDA and Triton): the post-norm output codes and sums, and the
  per-channel math of the rapids training step (`kernels.fused`).
"""

import torch
import torch.nn.functional as F
from torch import nn

from cascade.model.kernels import TRITON, runtime

if TRITON:
    from cascade.model.kernels.norm import batchnorm


def _runs(x: torch.Tensor, norm: nn.Module) -> bool:
    """The kernels run x: Triton, a CUDA tensor of fp32 or narrower, `runtime.available`, and a
    training-mode BatchNorm1d."""
    return (
        TRITON
        and x.is_cuda
        and x.dtype != torch.float64
        and isinstance(norm, nn.BatchNorm1d)
        and norm.training
        and runtime.available()
    )


def bn_act(y: torch.Tensor, norm: nn.Module, act=None) -> torch.Tensor | None:
    """act(norm(y)) over the last axis of y, with act SiLU or None (the identity), or None where
    the kernels do not run."""
    if act not in (None, F.silu) or not _runs(y, norm):
        return None
    return batchnorm.bn_act(y, norm, silu=act is not None)


def residual_bn(
    x: torch.Tensor,
    m: torch.Tensor,
    gamma: torch.Tensor,
    norm: nn.Module,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """norm(x + gamma * m) over the last axis in out_dtype (`batchnorm.residual_bn`), or None
    where the kernels do not run."""
    if not _runs(x, norm):
        return None
    return batchnorm.residual_bn(x, m, gamma, norm, out_dtype)
