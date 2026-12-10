"""Pointwise (1x1) maps on CUDA, with fused prologues and epilogues.

- `bn_mlp` (`mlp`, a Triton forward and the CUDA backward of `mlp_bwd`): the BatchNorm, expand,
  SiLU and contract of the float inverted step, with its residual and post-norm. It returns
  None where the kernels do not run.
- The row kernels (`row_fwd`, `row_bwd`, `row_bwd_wide`, CUDA): the row part of a quantized
  step of the rapids training step (`kernels.fused`): `row_forward`, `row_post` and
  `row_backward`, at the widths of `rows_supported`.
- `table_grad` (`embed`, Triton): the gradient of an embedding table lookup.
"""

import torch
import torch.nn.functional as F
from torch import nn

from cascade.model.kernels import TRITON, runtime

if TRITON:
    from cascade.model.kernels.norm import batchnorm
    from cascade.model.kernels.pointwise import mlp, row_bwd, row_bwd_wide, row_fwd
    from cascade.model.kernels.pointwise.embed import table_grad
    from cascade.model.kernels.pointwise.row_fwd import row_forward, row_post

__all__ = ["bn_mlp", "row_backward", "row_forward", "row_post", "rows_supported", "table_grad"]


def _dense(m: nn.Module) -> bool:
    return isinstance(m, nn.Linear) and m.bias is None


def bn_mlp(
    x: torch.Tensor,
    norm: nn.Module,
    expand: nn.Module,
    expand_bias: torch.Tensor,
    contract: nn.Module,
    act,
    gamma: torch.Tensor | None = None,
    skip: torch.Tensor | None = None,
    post_norm: nn.Module | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """contract(act(norm(x) @ expand + expand_bias)) of the float inverted step in training, or
    None where the kernels do not run.

    With skip, the result is post_norm(skip + gamma * contract(...)) in out_dtype: the sum rounds
    to out_dtype before the post-norm. The kernels run a bf16 x (..., C) on CUDA with
    training-mode BatchNorms, act = SiLU, `expand` and `contract` dense maps without bias, and
    the widths of `mlp.supports`.
    """
    if not (TRITON and x.is_cuda and act is F.silu and _dense(expand) and _dense(contract)):
        return None
    norms = (norm,) if skip is None else (norm, post_norm)
    if not all(isinstance(n, nn.BatchNorm1d) and n.training for n in norms):
        return None
    if not mlp.supports(*expand.weight.shape[::-1], x.dtype):
        return None
    w = (expand.weight, expand_bias, contract.weight)
    if skip is None:
        return mlp.bn_mlp(x, norm, *w)
    y = mlp.bn_mlp(x, norm, *w, gamma, skip, out_dtype)
    return batchnorm.bn_act(y, post_norm, silu=False)


@torch.compiler.assume_constant_result
def rows_supported(c: int, e: int) -> bool:
    """Return True when the row kernels run C channels and E expand channels: the forward has a
    launch configuration for (C, E), the backward one for C (`row_bwd` at C = 32,
    `row_bwd_wide` elsewhere), and every launch fits the device's shared memory.

    torch.compile takes the result as a constant: Dynamo fails in its guard on the tables.
    """
    if (c, e) not in row_fwd.BLOCKS or not (c == 32 or c in row_bwd_wide.NW):
        return False
    need = [row_fwd.smem(c, e, post) for post in (False, True)]
    if c == 32:
        need += [row_bwd.SMEM, row_bwd.SMEM_POST]
    else:
        flags = [(post, mread) for post in (False, True) for mread in (False, True)]
        need += [n for post, mread in flags for n in row_bwd_wide.pass_smem(c, e, post, mread)]
    return max(need) <= runtime.smem_limit()


def row_backward(dw, skip_codes, gy, vec, scal, de, dc, post, m):
    """(g_dw, skip gradient, pvec, pmat) of the backward row kernel.

    m is the forward's m; `row_bwd_wide` reads it at some widths.
    """
    if dw.shape[-1] != 32:
        return row_bwd_wide.row_backward(dw, skip_codes, gy, vec, scal, de, dc, m, post)
    return row_bwd.row_backward(dw, skip_codes, gy, vec, scal, de, dc, post)
