"""Deployment parameters of the streaming FPGA decoder.

The parameters are the boundary between the model and the hardware. The RTL
has no programmable memories: `decoder_params_pkg.sv` (cascade/fpga/gen/surface.py)
holds every constant except the Monarch weights, which da4ml compiles into
the generated cores.

The field names and shapes are the surface keys of the export schema
(the integer export of cascade.export, docs/integer_spec.md),
so an export `.npz` loads directly.

The head follows the trunk. It is one more step without a residual, the
last step of the stacked export arrays (index `depth`). For each of the d
data qubits of the logical column, a 2x2x2 depthwise check-to-data conv (one
kernel per channel and data-qubit parity), a Monarch expand, and a Monarch
contract make a C-channel INT8 vector. The pool sums the d vectors. The
package names the head tables HEAD_*, and the head cores are `monarch_he`
and `monarch_hc`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

# Every requant multiplier is a power of two rq = 2**(WIDE_SHIFT - n); the depthwise and expand
# requants are rounding shifts by n in fabric. The expand activation is leaky: a negative code
# shifts right by LEAKY_SHIFT bits (floor). Every export carries it as `negative_slope_shift`.
from cascade.model.quant.hardware import (
    ACC_BITS,
    LEAKY_SHIFT,
    RESIDUAL_M_BITS,
    RESIDUAL_P_BITS,
    RESIDUAL_T_BITS,
    WIDE_SHIFT,
    requant_shifts,
)

NUM_EMBEDDINGS = 3
SITE_TYPES = 2
DW_TAPS = 27  # 3 time taps x 9 spatial taps
HEAD_DW_TAPS = 8  # 2 time taps x 4 spatial taps

# The surface depthwise accumulator (decoder_pkg ACC_W_DW): the 27-term sum of INT8 products
# fits 21 signed bits. Depthwise shifts reach at most this. The BB and color packages set their
# own widths (bb.BB_DW_ACC_BITS, color.COLOR_DW_ACC_BITS).
SURFACE_DW_ACC_BITS = 21

# Monarch factors, [block][out][in], for C channels and E = 2C expanded
# channels. Expand: C -> E in nb blocks, w1 (nb, C/nb, C/nb) and w2 (nb,
# E/nb, C/nb). Contract: E -> C in nb blocks, w1 (nb, C/nb, E/nb) and w2
# (nb, C/nb, C/nb). The export sets nb.
# Array shapes. "L" is the trunk depth and "S" = L + 1 the steps with a
# Monarch pair: the trunk layers, then the head. "C" is the channel count,
# "E" = 2C, "G" the GRU hidden size, and "3G" the three GRU gates.
_SPECS = {
    "embedding": ((NUM_EMBEDDINGS, "C"), np.int8),
    # [layer][channel][site type 0=X,1=Z][time tap, newest first][3 * (dy + 1) + (dx + 1)]
    "depthwise_weight": (("L", "C", SITE_TYPES, 3, 9), np.int8),
    # The arrays of S rows hold the trunk layers, then the head.
    "depthwise_rq": (("S", "C"), np.uint32),
    # Shapes checked by _validate_monarch_layout.
    "expand_w1": (None, np.int8),
    "expand_w2": (None, np.int8),
    "expand_bias": (("S", "E"), np.int32),
    "expand_rq": (("S", "E"), np.uint32),
    "contract_w1": (None, np.int8),
    "contract_w2": (None, np.int8),
    # The contract requant of the one step without a residual: the head.
    "contract_rq": ((1, "C"), np.uint32),
    # Post-norm residual stage (docs/integer_spec.md), [layer][channel]:
    # code = clamp(((x * skip_mult) << skip_shift) + ((acc * mult) << main_shift) + offset >> shift).
    # The surface RTL adds on the DSP58 pre-adder and multiplies once, so skip_mult == mult.
    "residual_skip_mult": (("L", "C"), np.int32),
    "residual_skip_shift": (("L", "C"), np.uint8),
    "residual_mult": (("L", "C"), np.int32),
    "residual_main_shift": (("L", "C"), np.uint8),
    "residual_offset": (("L", "C"), np.int64),
    "residual_shift": (("L", "C"), np.uint8),
    # [channel][parity 0=even,1=odd][time: 0 = round t+1, 1 = round t][2 * ky + kx]
    "head_depthwise_weight": (("C", 2, 2, 4), np.int8),
    "logical_column": ((1,), np.int32),
    "dequant_scale": ((1,), np.float32),
    "pre_gru_weight": (("C", "C"), np.float32),
    "pre_gru_bias": (("C",), np.float32),
    # GRU rows: gates r, z, n (torch.nn.GRU order), G rows each
    "gru_weight_ih": (("3G", "C"), np.float32),
    "gru_weight_hh": (("3G", "G"), np.float32),
    "gru_bias_ih": (("3G",), np.float32),
    "gru_bias_hh": (("3G",), np.float32),
    "readout_weight": (("G",), np.float32),
    "readout_bias": ((1,), np.float32),
}

# Largest |INT8 code|, -128: the bound of every Monarch input, the leaky expand codes included.
CODE_MAX = 128

# The Monarch cores output ACC_BITS-bit accumulators. monarch (rtl/common)
# requants each expand output in MONARCH_REQUANT_LAT cycles (shift_requant.sv).
MONARCH_REQUANT_LAT = 2


@dataclass
class DecoderParameters:
    embedding: np.ndarray
    depthwise_weight: np.ndarray
    depthwise_rq: np.ndarray
    expand_w1: np.ndarray
    expand_w2: np.ndarray
    expand_bias: np.ndarray
    expand_rq: np.ndarray
    contract_w1: np.ndarray
    contract_w2: np.ndarray
    contract_rq: np.ndarray
    residual_skip_mult: np.ndarray
    residual_skip_shift: np.ndarray
    residual_mult: np.ndarray
    residual_main_shift: np.ndarray
    residual_offset: np.ndarray
    residual_shift: np.ndarray
    head_depthwise_weight: np.ndarray
    logical_column: np.ndarray
    dequant_scale: np.ndarray
    pre_gru_weight: np.ndarray
    pre_gru_bias: np.ndarray
    gru_weight_ih: np.ndarray
    gru_weight_hh: np.ndarray
    gru_bias_ih: np.ndarray
    gru_bias_hh: np.ndarray
    readout_weight: np.ndarray
    readout_bias: np.ndarray
    code_distance: int
    negative_slope_shift: int = LEAKY_SHIFT

    @property
    def depth(self) -> int:
        """Trunk layers. The head is step `depth` of the stacked arrays."""
        return self.depthwise_weight.shape[0]

    @property
    def channels(self) -> int:
        """Channels C of the trunk and the head."""
        return self.embedding.shape[-1]

    @property
    def expanded(self) -> int:
        """Channels E = 2C between the Monarch expand and contract."""
        return 2 * self.channels

    @property
    def gru_hidden(self) -> int:
        """Hidden size G of the GRU."""
        return self.gru_weight_hh.shape[-1]

    @property
    def grid(self) -> int:
        """Width d + 1 of the (d+1) x (d+1) stabilizer grid."""
        return self.code_distance + 1

    def __post_init__(self) -> None:
        # The DSPFP32 treats subnormal operands as zero; flush them here so the
        # reference and the RTL see the same constants.
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, np.ndarray) and value.dtype == np.float32:
                setattr(self, field.name, ftz(value))

    def validate(self) -> None:
        if self.negative_slope_shift != LEAKY_SHIFT:
            raise ValueError(f"negative_slope_shift must be {LEAKY_SHIFT}")
        if self.depthwise_weight.ndim != 5 or self.depth < 1:
            raise ValueError(f"depthwise_weight must be 5-D, got {self.depthwise_weight.shape}")
        if self.code_distance < 3 or self.code_distance % 2 == 0:
            raise ValueError(f"code_distance must be odd and at least 3, got {self.code_distance}")
        if self.embedding.ndim != 2 or self.gru_weight_hh.ndim != 2:
            raise ValueError("embedding and gru_weight_hh must be 2-D")
        sizes = {
            "L": self.depth,
            "S": self.depth + 1,
            "C": self.channels,
            "E": self.expanded,
            "G": self.gru_hidden,
            "3G": 3 * self.gru_hidden,
        }
        for field in _array_fields():
            value = getattr(self, field.name)
            shape, dtype = _SPECS[field.name]
            if shape is not None:
                shape = tuple(sizes.get(n, n) for n in shape)
            if (
                not isinstance(value, np.ndarray)
                or (shape is not None and value.shape != shape)
                or value.dtype != dtype
            ):
                raise ValueError(
                    f"{field.name} must be {np.dtype(dtype)}{shape}, got "
                    f"{getattr(value, 'dtype', type(value))}"
                    f"{getattr(value, 'shape', '')}"
                )
            if value.dtype == np.float32 and not np.all(np.isfinite(value)):
                raise ValueError(f"{field.name} must be finite")
        self._validate_monarch_layout()
        if np.any(self.embedding[0] != 0):
            raise ValueError("embedding row 0 is the inactive-site row and must be zero")
        for name in ("expand_w1", "expand_w2", "contract_w1", "contract_w2"):
            value = getattr(self, name)
            if np.any(value < -8) or np.any(value > 7):
                raise ValueError(f"{name} contains values outside signed INT4")
        if not 0 <= self.logical_column[0] <= self.grid - 2:
            raise ValueError(f"logical_column must be in [0, {self.grid - 2}]")
        # Every requant is a shift (shift_requant.sv): a power-of-two
        # multiplier, and a shift of at most ACC_BITS. A trunk depthwise
        # shift fits the SURFACE_DW_ACC_BITS-bit sum.
        for name in ("depthwise_rq", "expand_rq", "contract_rq"):
            checked_shifts(getattr(self, name), name)
        checked_shifts(self.depthwise_rq[: self.depth], "depthwise_rq of the trunk",
                       SURFACE_DW_ACC_BITS)  # fmt: skip
        self._validate_residual()
        self._validate_head()

    def _validate_monarch_layout(self) -> None:
        """Check that each Monarch pair is C -> E -> C with nb blocks that divide C."""
        c, e, steps = self.channels, self.expanded, self.depth + 1
        for kind, inp, out in (("expand", c, e), ("contract", e, c)):
            w1 = getattr(self, f"{kind}_w1").shape
            w2 = getattr(self, f"{kind}_w2").shape
            if len(w1) != 4 or len(w2) != 4:
                raise ValueError(f"{kind}_w1 and {kind}_w2 must be 4-D, got {w1} and {w2}")
            nb = w1[1]
            expected = ((steps, nb, c // nb, inp // nb), (steps, nb, out // nb, c // nb))
            if c % nb or (w1, w2) != expected:
                raise ValueError(
                    f"{kind}_w1 {w1} and {kind}_w2 {w2} are not a {inp} -> {out} Monarch "
                    f"pair; with {nb} blocks they must be {expected[0]} and {expected[1]}"
                )

    def _validate_head(self) -> None:
        """Check that every value that enters a head requant fits ACC_BITS signed bits.

        The bounds take INT8 inputs of magnitude 128 and include the bias.
        """
        head = self.depth
        dw = np.abs(self.head_depthwise_weight.astype(np.int64)).reshape(self.channels, 2, -1)
        expand = monarch_bound(self.expand_w1[head], self.expand_w2[head], CODE_MAX)
        bounds = {
            "depthwise": dw.sum(axis=-1).max() * 128,
            "expand": (expand + np.abs(self.expand_bias[head].astype(np.int64))).max(),
            "contract": monarch_bound(
                self.contract_w1[head], self.contract_w2[head], CODE_MAX
            ).max(),
        }
        for name, bound in bounds.items():
            if bound >= 1 << (ACC_BITS - 1):
                raise ValueError(
                    f"the head {name} sum can reach {bound}; its requant takes {ACC_BITS} bits"
                )

    def _validate_residual(self) -> None:
        """Check that the post-norm stage fits the ports of one DSP58 per channel."""
        if np.any(self.residual_skip_mult != self.residual_mult):
            raise ValueError("residual_skip_mult must equal residual_mult (one multiplier)")
        if np.any((self.residual_skip_shift > 0) & (self.residual_main_shift > 0)):
            raise ValueError(
                "at most one of residual_skip_shift and residual_main_shift is nonzero"
            )
        mult = self.residual_mult.astype(np.int64)
        shift = self.residual_shift.astype(np.int64)
        if np.any(np.abs(mult) >= 1 << (RESIDUAL_M_BITS - 1)):
            raise ValueError(f"residual_mult must fit {RESIDUAL_M_BITS} signed bits")
        if np.any(shift < 1) or np.any(shift >= RESIDUAL_P_BITS):
            raise ValueError(f"residual_shift must be in [1, {RESIDUAL_P_BITS - 1}]")
        # Worst-case |t| per channel: an INT8 skip code and the contract
        # accumulator of INT8 expand codes.
        acc = np.stack(
            [
                monarch_bound(self.contract_w1[layer], self.contract_w2[layer], CODE_MAX)
                for layer in range(self.depth)
            ]
        )
        check_residual_ports(acc, self.residual_skip_shift, self.residual_main_shift, mult,
                             self.residual_offset, "the trunk")  # fmt: skip

    def save(self, path: str | Path) -> None:
        """Save the arrays in the layout of the export."""
        self.validate()
        arrays = {f.name: getattr(self, f.name) for f in _array_fields()}
        arrays["negative_slope_shift"] = np.array([self.negative_slope_shift], dtype=np.int8)
        arrays["code"] = np.array([self.code_distance], dtype=np.int32)
        arrays["decoder"] = np.array("surface")
        arrays["shifts"] = np.array([WIDE_SHIFT, WIDE_SHIFT], dtype=np.int32)
        arrays["site_x_parity"] = np.array([0], dtype=np.int32)
        arrays["pool_support"] = np.arange(self.code_distance, dtype=np.int32)[None]
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> DecoderParameters:
        """Load the parameters of a surface export .npz (the integer export of cascade.export)."""
        with np.load(path, allow_pickle=False) as archive:
            return cls.from_export({k: archive[k] for k in archive.files}, str(path))

    @classmethod
    def from_export(
        cls, arrays: dict[str, np.ndarray], name: str = "the export"
    ) -> DecoderParameters:
        """The parameters of a surface export (the integer export of cascade.export).

        The RTL takes power-of-two depthwise requants (`shifts[0]` = 28).
        Extra arrays are ignored.
        """
        if "decoder" in arrays and str(arrays["decoder"]) != "surface":
            raise ValueError(f"{name} is a {arrays['decoder']} export, not a surface export")
        missing = [f.name for f in _array_fields() if f.name not in arrays]
        if missing:
            raise ValueError(f"{name} lacks {', '.join(missing)}")
        values = {f.name: arrays[f.name] for f in _array_fields()}
        if "negative_slope_shift" not in arrays:
            raise ValueError(
                f"{name} lacks negative_slope_shift; only leaky decoders are supported"
            )
        values["negative_slope_shift"] = int(arrays["negative_slope_shift"][0])
        if "code" not in arrays:
            raise ValueError(f"{name} lacks code")
        values["code_distance"] = int(arrays["code"][0])
        # The RTL takes X checks on the even sites and pools every head output in order.
        if "site_x_parity" in arrays and int(arrays["site_x_parity"][0]) != 0:
            raise ValueError(
                f"{name} has X checks on the odd sites; the RTL takes them on the even"
            )
        if "pool_support" in arrays and not np.array_equal(
            arrays["pool_support"], np.arange(values["code_distance"])[None]
        ):
            raise ValueError(f"{name}: pool_support must be every head output, in order")
        if "shifts" in arrays and int(arrays["shifts"][0]) != WIDE_SHIFT:
            raise ValueError(
                f"{name} has a depthwise shift of {int(arrays['shifts'][0])}; the RTL takes "
                f"power-of-two depthwise requants (shift {WIDE_SHIFT})"
            )
        params = cls(**values)
        params.validate()
        return params


def ftz(value: np.ndarray) -> np.ndarray:
    """Flush subnormal float32 values to signed zero, as the DSPFP32 does."""
    tiny = np.abs(value) < np.finfo(np.float32).tiny
    return np.where(tiny, np.float32(0) * np.sign(value), value).astype(np.float32)


def _array_fields():
    """Return the dataclass fields that hold export arrays."""
    return [f for f in fields(DecoderParameters) if f.name in _SPECS]


def monarch_apply(w1: np.ndarray, w2: np.ndarray, x, einsum=np.einsum):
    """Apply a Monarch factor pair to one input: block-diagonal w1, shuffle, block-diagonal w2.

    Output channel b*out + o of a block-diagonal factor is row o of block b. `einsum` is NumPy's,
    or da4ml's on a traced input (cores.monarch_trace).
    """
    blocks, _, width = w1.shape
    y = einsum("bij,bj->bi", w1, x.reshape(blocks, width)).transpose().flatten()
    return einsum("bij,bj->bi", w2, y.reshape(w2.shape[0], w2.shape[2])).flatten()


def monarch_bound(w1: np.ndarray, w2: np.ndarray, x_max: int) -> np.ndarray:
    """Largest |output| per channel of a Monarch pair, for inputs of magnitude <= x_max."""
    w1, w2 = np.abs(w1.astype(np.int64)), np.abs(w2.astype(np.int64))
    return monarch_apply(w1, w2, np.full(w1.shape[0] * w1.shape[2], x_max, dtype=np.int64))


def checked_shifts(rq: np.ndarray, name: str, max_shift: int = ACC_BITS) -> np.ndarray:
    """`requant_shifts(rq)`; raise unless every rq is a power of two with a shift in [0, max_shift]."""
    rq = np.asarray(rq).astype(np.int64)
    if np.any(rq < 1) or np.any(rq & (rq - 1)) or np.any(rq > 1 << WIDE_SHIFT):
        raise ValueError(f"{name} must hold powers of two up to 2**{WIDE_SHIFT}")
    n = requant_shifts(rq)
    if np.any(n > max_shift):
        raise ValueError(f"{name} must be at least 2**{WIDE_SHIFT - max_shift}")
    return n


def check_residual_ports(acc, skip_shift, main_shift, mult, offset, name: str) -> None:
    """Raise unless the pre-adder form of the residual stage fits one DSP58 per channel.

    `acc` bounds |contract accumulator|. The pre-adder sum t = (128 << skip_shift) +
    (acc << main_shift) must fit RESIDUAL_T_BITS, and t |mult| + |offset| RESIDUAL_P_BITS.
    """
    i64 = lambda a: np.asarray(a).astype(np.int64)
    t = (128 << i64(skip_shift)) + (i64(acc) << i64(main_shift))
    if np.any(t >= 1 << (RESIDUAL_T_BITS - 1)):
        raise ValueError(
            f"{name}: the residual sum t can reach {t.max()}; the DSP58 pre-adder takes "
            f"{RESIDUAL_T_BITS} bits"
        )
    p = t * np.abs(i64(mult)) + np.abs(i64(offset))
    if np.any(p >= 1 << (RESIDUAL_P_BITS - 1)):
        raise ValueError(
            f"{name}: the residual product can reach {p.max()}; the DSP58 takes "
            f"{RESIDUAL_P_BITS} bits"
        )
