"""Sigmoid and tanh tables of the FP32 GRU.

LUT(x) = table[clip(rint(x * 2**frac), -512, 511) + 512], where rint rounds
half to even. Each entry is float32 of the float64 function at the grid
point. The model trains with the same tables (cascade.model.quant.qat).
"""

import numpy as np

from cascade.model.quant.hardware import SIG_FRAC, TANH_FRAC

SIZE = 1024


def _table(function, frac: int) -> np.ndarray:
    points = (np.arange(SIZE, dtype=np.float64) - SIZE // 2) / (1 << frac)
    return function(points).astype(np.float32).view(np.uint32)


SIG_TABLE = _table(lambda x: 1 / (1 + np.exp(-x)), SIG_FRAC)
TANH_TABLE = _table(np.tanh, TANH_FRAC)
