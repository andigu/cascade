"""Shifts and port widths of the FPGA datapath.

The integer model (`integer.py`, `qat.py`) and the RTL generators (`cascade.fpga.gen`) read these
values. The module imports only numpy, so the generators run without torch. Every width counts
the bits of a signed value.
"""

import numpy as np

# Every wide requant: a power-of-two multiplier and an arithmetic right shift by WIDE_SHIFT.
WIDE_SHIFT = 28
# The leaky activation: a negative value shifts right by LEAKY_SHIFT, a slope of 2**-3.
LEAKY_SHIFT = 3
# The Monarch cores output ACC_BITS-bit accumulators. Every value that enters a surface or color
# head requant, bias included, fits ACC_BITS bits, and each head requant shifts by at most ACC_BITS.
ACC_BITS = 24
# One DSP58 per channel computes the pre-adder form of the residual stage (rtl/common/post_norm.sv):
# the pre-adder sum t, the multiplier M, and the post-adder sum p.
RESIDUAL_T_BITS = 27
RESIDUAL_M_BITS = 24
RESIDUAL_P_BITS = 58
RESIDUAL_T_MAX, RESIDUAL_P_MAX = 1 << (RESIDUAL_T_BITS - 1), 1 << (RESIDUAL_P_BITS - 1)
# The GRU evaluates sigmoid and tanh by 1024-entry fp32 tables. The input rounds to a grid of
# 2**-SIG_FRAC (sigmoid, range [-8, 8)) or 2**-TANH_FRAC (tanh, range [-4, 4)).
SIG_FRAC, TANH_FRAC = 6, 7


def requant_shifts(rq: np.ndarray) -> np.ndarray:
    """s with rq = 2**(WIDE_SHIFT - s): the requant is a shift right by s."""
    return WIDE_SHIFT - np.log2(rq.astype(np.float64)).astype(np.int64)


def requant_adds(bias, rq: np.ndarray) -> np.ndarray:
    """Return the constant added before the shift: the bias plus the rounding half.

    The half of a shift by 0 (a plain clamp) is 0.
    """
    return np.asarray(bias, dtype=np.int64) + ((1 << requant_shifts(rq)) >> 1)
