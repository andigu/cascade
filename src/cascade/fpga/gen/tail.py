"""Cycle and DSPFP32 counts of the FP32 tail (gru_cell), for the surface and color generators."""

from __future__ import annotations

import numpy as np

# Cycles of one DSPFP32 operation: fp32_pkg::FP_LAT (cascade/fpga/rtl/common/fp32_pkg.sv).
FP_LAT = 4


def tail_elem_cycles(fast_loop: bool = False) -> int:
    """Cycles of the elementwise pipeline of gru_cell.

    6 multiply-adds and 2 tables of FP_LAT + 3 cycles each. With `fast_loop` (ELEM_FUSE, LUT_FAST): 4 multiply-adds
    and 2 tables of 4 cycles.
    """
    if fast_loop:
        return 4 * FP_LAT + 2 * 4
    return 6 * FP_LAT + 2 * (FP_LAT + 3)


def tail_round_cycles(
    inputs: int,
    hidden: int,
    engines: int = 1,
    lanes: int = 1,
    ih_on_p: bool = False,
    fast_loop: bool = False,
) -> int:
    """Fewest cycles per round of the FP32 tail (gru_cell with H_LANES = lanes).

    The GRU recurrence takes hidden / lanes W_hh issues, the W_hh dot product
    FP_LAT (ceil(log2 G) + 2), and the elementwise pipeline
    (`tail_elem_cycles`). The W_ih engines take one lane per cycle, and phase
    P ceil(IN / engines) rows; each needs 2 more cycles. `engines` is the
    P_ENGINES of gru_cell. With `ih_on_p` (gru_cell IH_ON_P) the phase P
    engines also take the W_ih lanes, so a round holds both.
    """
    dot_hh = FP_LAT * (int(np.ceil(np.log2(hidden))) + 2)
    p_rows = -(-inputs // engines)
    return max(
        hidden // lanes + dot_hh + tail_elem_cycles(fast_loop),
        hidden + 2,
        p_rows + 2,
        p_rows + hidden if ih_on_p else 0,
    )


def tail_unfolded_round_cycles(inputs: int, hidden: int) -> int:
    """Fewest cycles per round of the unfolded FP32 tail (gru_cell with H_LANES = 0).

    Lane j of a round issues its W_ih and W_hh rows in cycle j of phase H;
    the next round reads word j of h at the same point. Word j is ready the
    larger dot product (FP_LAT (ceil(log2 max(IN, G)) + 2)), the
    elementwise pipeline (`tail_elem_cycles`) and 3 cycles later. So a round
    takes at least G + that many cycles.
    """
    dot = FP_LAT * (int(np.ceil(np.log2(max(inputs, hidden)))) + 2)
    return hidden + dot + tail_elem_cycles() + 3


def tail_folded_round_cycles(inputs: int, hidden: int) -> int:
    """Fewest cycles per round of the folded FP32 tail (gru_cell FOLD_GATES).

    Two limits apply:
    - The recurrence. Phase H issues the r, z and n rows of a lane on 3 consecutive cycles,
      so it takes 2G cycles more than in the unfolded tail (`tail_unfolded_round_cycles`). The
      unfolded tail reads the old state word of a lane 2 cycles before its W_hh issue; the
      folded tail reads it at the r issue. So the next round may read the state 2 cycles later.
    - The shared engine. The W_ih engine also runs phase P, so the IN phase P rows of a round
      must follow the 3G phase H rows of the round before. Those start IN + 7 cycles and the
      W_ih dot product (FP_LAT (ceil(log2 IN) + 2)) after the round arrives. Phase P
      starts 4 cycles after it.
    """
    dot_ih = FP_LAT * (int(np.ceil(np.log2(inputs))) + 2)
    return max(
        tail_unfolded_round_cycles(inputs, hidden) + 2 * hidden - 2,
        inputs + dot_ih + 7 + 3 * hidden - 4,
    )


def tail_dspfp(
    inputs: int,
    hidden: int,
    engines: int,
    lanes: int,
    ih_on_p: bool = False,
    fast_loop: bool = False,
    ih_fold: bool = False,
) -> int:
    """DSPFP32s of gru_cell: 2 N per fp32_dot_tree of N inputs, 10 per elementwise pipeline.

    Phase P has `engines` engines and phase H 3 W_ih engines (N = IN). Phase H has
    one W_ih engine with `ih_fold` (gru_cell IH_FOLD), and none with `ih_on_p`. Each
    of `lanes` lanes has 3 W_hh engines (N = G) and an elementwise pipeline. With
    `fast_loop` an elementwise pipeline has 5 (2 fused multiply-adds, no
    table-index adds).
    """
    elem = 5 if fast_loop else 10
    ih = 0 if ih_on_p else (1 if ih_fold else 3)
    return 2 * inputs * (engines + ih) + lanes * (6 * hidden + elem)
