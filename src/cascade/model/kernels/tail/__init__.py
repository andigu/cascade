"""The GRU of the tail on CUDA.

- `last_state(gru, x)` (`gru`, Triton): the exact GRU of the float tail, forward and backward.
- `gru_scan(gru, x)` (`lut_gru`, CUDA and Triton): the GRU with table gates of the quantized tail.
- `bb_head` (CUDA): the BB pool, pre, GRU and readout of the rapids training step
  (`kernels.fused`).

`last_state` and `gru_scan` return None where their kernel does not run, and for a start state
h0: the kernels start at zero.
"""

import torch

from cascade.model.kernels import TRITON, runtime
from cascade.model.quant.qat import SIG_STEP, TANH_STEP

if TRITON:
    from cascade.model.kernels.tail import gru as exact_gru
    from cascade.model.kernels.tail import lut_gru


def last_state(gru, x: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor | None:
    """The state (N, H) of the exact `gru` after the last round of x (N, T, P), or None."""
    if h0 is not None:
        return None
    if not (TRITON and x.is_cuda and runtime.available() and exact_gru.applies(gru, x)):
        return None
    return exact_gru.last_state(gru, x)


def gru_scan(gru, x: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor | None:
    """The state of every round (B, T, H) of the table-gate `gru` on x (B, T, P), or None."""
    if h0 is not None or not (TRITON and gru.lut and lut_gru.supported(x, gru.hidden_size)):
        return None
    return lut_gru.gru_scan(
        x @ gru.weight_ih.T + gru.bias_ih, gru.weight_hh, gru.bias_hh, gru.sig_table,
        gru.tanh_table, SIG_STEP, TANH_STEP,
    )  # fmt: skip
