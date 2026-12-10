"""Triton helpers that the Triton kernels (`conv.bb`, `conv.stencil`, `tail.gru`) share.

Only those kernel modules import this module, so a host without Triton never loads it.
"""

import torch
import triton
import triton.language as tl
from torch.library import wrap_triton


def _prune(configs, named_args, **kwargs):
    """Drop the tiles wider than the channels: they only load masked zeros."""
    args = named_args | kwargs
    ci = max(16, triton.next_power_of_2(args["CI"]))
    co = max(16, triton.next_power_of_2(args["CO"]))
    kept = [c for c in configs if c.kwargs["BLOCK_K"] <= ci and c.kwargs["BLOCK_N"] <= co]
    return kept or configs[:1]


def deterministic() -> bool:
    """Return True when training asks for reproducible kernels: `train.deterministic` sets
    torch.backends.cudnn.deterministic, and torch.use_deterministic_algorithms also counts."""
    return torch.backends.cudnn.deterministic or torch.are_deterministic_algorithms_enabled()


def _launch(kernel, configs, grid, *args, **kwargs) -> None:
    """Launch an autotuned kernel, or in deterministic mode its first config that `_prune`
    keeps for these channels."""
    if not deterministic():
        wrap_triton(kernel)[grid](*args, **kwargs)
        return
    cfg = _prune(configs, {}, **kwargs)[0]
    wrap_triton(kernel.fn)[grid](
        *args, **kwargs, **cfg.kwargs, num_warps=cfg.num_warps, num_stages=cfg.num_stages
    )


@triton.jit
def dot(a, b, acc, IEEE: tl.constexpr):
    """tl.dot accumulating into acc; with IEEE, in exact fp32."""
    if IEEE:
        acc = tl.dot(a, b, acc=acc, input_precision="ieee")
    else:
        acc = tl.dot(a, b, acc=acc)
    return acc


def _slices(rows: int, ws_bytes: int) -> int:
    """Weight-gradient slices: about 8192 rows each, at most 128, at most 512 MiB of workspace."""
    return max(1, min(128, rows // 8192, (512 << 20) // ws_bytes))
