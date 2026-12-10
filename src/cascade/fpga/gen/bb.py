"""Generate the BB decoder's RTL constant package and Monarch cores.

    python -m cascade.fpga.flow gen bb144_w32nb4 --export EXPORT.npz [--gen-dir DIR]   # a final build
    python -m cascade.fpga.gen.bb --export EXPORT.npz [--round-cycles N] [--split K] [--gen-dir DIR]

EXPORT.npz is a BB integer export of cascade.export (docs/integer_spec.md). The code (l, m)
comes from its `code` key. The default output is BUILD/gen/bb (cascade.fpga.BUILD). The expand
activation is the leaky one (slope 1/8).

The sites of a frame stream in a folded column sweep (`_fold_order`), not in the model order
(type, then x m + y); stream_order.npz records the order. A half-step starts its output frame D
positions into its input frame (early start): D = max over output positions j of (largest input
position among the neighbors of j) + 1 - j. Neither changes the arithmetic.

--dw-pad sets BB_DW_PAD, the fabric registers between the depthwise requant
and the Monarch input (default 0). Each pad register adds one cycle per
half-step to the decision latency.

--round-cycles sets the fewest cycles between frame starts (bb_top ROUND_CYCLES; default and
minimum: one cycle per site of a frame, 2 l m). --split K builds the decoder on two FPGAs: part
a holds half-steps 0 to K - 1, part b the rest (bb_top STEP_HI, STEP_LO). The manifest records
both; synthesis reads them there.

--slr-split N0,N1,... puts N0 half-steps in the first SLR, N1 in the next, and so
on, in stream order; --slr-order down makes the first SLR the top one the chip
uses. The controller sits with the first half-step, the pool and the tail with
the last; a last count of 0 gives the tail an SLR alone. With --split,
--slr-split and --slr-order describe part a and --slr-split-b and
--slr-order-b part b; --sll-spread-b K splits the data bits of each part b SLR
crossing over K column groups. These options only set the floorplan data
(cascade/fpga/gen/floorplan.py); without --slr-split the output
directory has none.

The output directory holds:

    params.npz          the parameters, as read
    decoder_params_pkg.sv  constants, tables, and core latencies for the RTL
    cores/              the da4ml cores: a Monarch expand and contract per half-step;
                        select/monarch_select.v, which picks a half-step's cores
    floorplan*.json     the floorplan data of each chip (with --slr-split)
    manifest.json       the inputs and tool versions of this run

Half-step i follows the export: step 2b is the check-to-data (c2d) half-step
of block b, step 2b + 1 its data-to-check (d2c) half-step, and the last step
is the head, one more c2d half-step.

## Frame banks

A half-step reads the 6 neighbors of an output site in each of 2 input
frames in one clock. Each frame is stored in 6 banks. Site (x, y) of type t
(X/Z checks, or L/R data) goes to bank t + 2 * ((x + y) mod 3)
at the address that ranks it among the sites of its bank.
The 6 neighbors of every output site then sit in 6 different banks. For an
output site of target type tau and residue r = (x + y) mod 3, tap k always
comes from the same bank, so the RTL applies the weight of tap
`bank_tap[kind][tau][r][j]` to the word of bank j, and the data needs no
routing.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cascade.fpga import generated_dir
from cascade.model.quant.hardware import requant_adds, requant_shifts

from . import cores, package
from .framework import Design, generate
from .params import (
    ACC_BITS,
    CODE_MAX,
    LEAKY_SHIFT,
    RESIDUAL_P_BITS,
    RESIDUAL_T_BITS,
    WIDE_SHIFT,
    checked_shifts,
    ftz,
    monarch_bound,
)

BANKS = 6
# Doubled-column shifts of the fold order (_fold_order): checks (X, Z), data (L, R).
FOLD_SHIFT = {"check": (0, -5), "data": (-3, -2)}
TIME_TAPS = 2
SPACE_TAPS = 6
# bb_pool: cycles from the input of a site to the cycle that can send a sum it completes.
POOL_SEND_LAT = 2


def tail_period_bound(hidden: int, cpl: int) -> int:
    """Fewest cycles between two inputs of one logical to bb_tail: L_H + CPL + A_REG + GATE_LAT + 2.

    The constants are those of fp32_pkg (FP_LAT), decoder_pkg (CELL_LAT, CHAIN_SEG, SEG_HOP) and
    bb_tail (A_REG, GATE_LAT); bb_tail checks the same bound at elaboration.
    """
    fp_lat, cell_lat, chain_seg, seg_hop, a_reg = 4, 4, 48, 3, 2
    l_h = (hidden - 1) + (seg_hop - 1) * ((hidden - 1) // chain_seg) + cell_lat
    gate_lat = 4 * fp_lat + 2 * (fp_lat + 4)
    return l_h + cpl + a_reg + gate_lat + 2


# Hardware limits (checked in `validate`).
BB_DW_ACC_BITS = 24  # depthwise accumulator into the requant DSP58, signed (bb_pkg BB_DW_ACC_W)
MANTISSA_BITS = 17  # post-norm mantissa M, signed: |M| < 2**16
RESIDUAL_A_BITS = RESIDUAL_T_BITS  # the contract accumulator into the DSP58 A port, signed

# Export keys that the generator reads, with their dtypes.
KEYS = {
    "embedding": np.int8,
    "c2d_neighbors": np.int32,
    "d2c_neighbors": np.int32,
    "depthwise_weight": np.int8,
    "depthwise_rq": np.uint32,
    "residual_skip_mult": np.int32,
    "residual_skip_shift": np.uint8,
    "residual_mult": np.int32,
    "residual_main_shift": np.uint8,
    "residual_offset": np.int64,
    "residual_shift": np.uint8,
    "expand_w1": np.int8,
    "expand_w2": np.int8,
    "expand_bias": np.int32,
    "expand_rq": np.uint32,
    "contract_w1": np.int8,
    "contract_w2": np.int8,
    "contract_rq": np.uint32,
    "pool_support": np.int32,
    "dequant_scale": np.float32,
    "pre_gru_weight": np.float32,
    "pre_gru_bias": np.float32,
    "gru_weight_ih": np.float32,
    "gru_weight_hh": np.float32,
    "gru_bias_ih": np.float32,
    "gru_bias_hh": np.float32,
    "readout_weight": np.float32,
    "readout_bias": np.float32,
    "shifts": np.int8,
}


@dataclass
class BBParameters:
    """The export of one BB model, with the geometry of its code."""

    l: int
    m: int
    arrays: dict[str, np.ndarray]

    def __getattr__(self, name: str) -> np.ndarray:
        try:
            return self.__dict__["arrays"][name]
        except KeyError:
            raise AttributeError(name) from None

    @classmethod
    def load(cls, path: Path) -> BBParameters:
        with np.load(path, allow_pickle=False) as archive:
            if "decoder" in archive.files and str(archive["decoder"]) != "bb":
                raise ValueError(f"{path} is a {archive['decoder']} export, not a BB export")
            missing = [k for k in KEYS if k not in archive.files]
            if missing:
                raise ValueError(f"{path} lacks {', '.join(missing)}")
            arrays = {k: archive[k].astype(dtype) for k, dtype in KEYS.items()}
            # Leaky expand activation: a negative requant code shifts right by
            # this amount before the clamp to [-128, 127].
            if "negative_slope_shift" not in archive.files:
                raise ValueError(f"{path} lacks negative_slope_shift (the leaky activation)")
            leak = archive["negative_slope_shift"]
            arrays["negative_slope_shift"] = np.asarray(leak, dtype=np.int8).reshape(1)
            if "code" not in archive.files:
                raise ValueError(f"{path} lacks code")
            lm = tuple(int(v) for v in archive["code"])
        for name, value in arrays.items():
            if value.dtype == np.float32:
                arrays[name] = ftz(value)
        params = cls(*lm, arrays)
        params.validate()
        return params

    # ---- shape -------------------------------------------------------------

    @property
    def sites(self) -> int:
        """Sites per frame: 2 l m checks, or 2 l m data qubits."""
        return 2 * self.l * self.m

    @property
    def channels(self) -> int:
        return self.embedding.shape[1]

    @property
    def expanded(self) -> int:
        """Expanded channels E of the Monarch MLP."""
        return self.expand_bias.shape[1]

    @property
    def depth(self) -> int:
        return self.residual_shift.shape[0]

    @property
    def steps(self) -> int:
        """Half-steps, the head included."""
        return 2 * self.depth + 1

    @property
    def c2d_steps(self) -> list[int]:
        """Steps with a contract requant: the c2d half-steps and the head."""
        return [*range(0, 2 * self.depth, 2), 2 * self.depth]

    # ---- stream order and banks -------------------------------------------

    def stream_order(self, kind: str) -> np.ndarray:
        """Model site at each stream position of a frame of `kind` ("check" or "data"): the
        folded column sweep (`_fold_order`)."""
        return _fold_order(self.l, self.m, kind)

    def type_residue(self, kind: str) -> tuple[np.ndarray, np.ndarray]:
        """Type and residue (x + y) mod 3 of the site at each stream position."""
        s = self.stream_order(kind)
        t, within = np.divmod(s, self.l * self.m)
        x, y = np.divmod(within, self.m)
        return t, (x + y) % 3

    def site_bank(self, kind: str = "check") -> tuple[np.ndarray, np.ndarray]:
        """(bank, address) of the site at each stream position of a frame of `kind`."""
        t, residue = self.type_residue(kind)
        bank = t + 2 * residue
        address = np.zeros(self.sites, dtype=np.int64)
        for b in range(BANKS):
            members = np.flatnonzero(bank == b)
            address[members] = np.arange(len(members))
        return bank, address

    @property
    def bank_depth(self) -> int:
        return max(
            int(np.bincount(self.site_bank(k)[0], minlength=BANKS).max()) for k in ("check", "data")
        )

    def start_offset(self, neighbors: np.ndarray, in_kind: str, out_kind: str) -> int:
        """D: output position j can start once input positions < j + D have arrived."""
        pos_in = np.argsort(self.stream_order(in_kind))
        nbr = pos_in[neighbors[self.stream_order(out_kind)]]
        return int((nbr.max(axis=1) + 1 - np.arange(self.sites)).max())

    def read_tables(
        self, neighbors: np.ndarray, in_kind: str = "check", out_kind: str = "data"
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read addresses (S_out, BANKS) and bank-to-tap map (2 types, 3 residues, BANKS).

        The output site at stream position j reads bank j' at address
        `address[j, j']` of the input frame. Bank j' holds tap
        `bank_tap[tau, r, j']` of every output site of type tau and residue r.
        Raises if two neighbors of a site share a bank, or if the tap of a bank
        is not a function of (tau, r).
        """
        bank, address = self.site_bank(in_kind)
        pos_in = np.argsort(self.stream_order(in_kind))
        nbr = pos_in[neighbors[self.stream_order(out_kind)]]  # input positions (S_out, 6)
        tau, residue = self.type_residue(out_kind)
        s = np.arange(self.sites)
        nb = bank[nbr]  # (S_out, 6)
        if np.any(np.sort(nb, axis=1) != np.arange(BANKS)):
            raise ValueError("the neighbors of a site share a bank: the banking does not apply")
        read = np.zeros((self.sites, BANKS), dtype=np.int64)
        tap_of = np.zeros((self.sites, BANKS), dtype=np.int64)
        rows = np.repeat(s, SPACE_TAPS)
        read[rows, nb.ravel()] = address[nbr].ravel()
        tap_of[rows, nb.ravel()] = np.tile(np.arange(SPACE_TAPS), self.sites)
        bank_tap = np.full((2, 3, BANKS), -1, dtype=np.int64)
        for t in range(2):
            for r in range(3):
                rows = tap_of[(tau == t) & (residue == r)]
                if len(rows) == 0 or np.any(rows != rows[:1]):
                    raise ValueError(f"tap order of type {t}, residue {r} varies across sites")
                bank_tap[t, r] = rows[0]
        return read, bank_tap

    def pool_mask(self) -> np.ndarray:
        """Bit k of entry j is set when the data site at stream position j is in the support
        of basis logical k.
        """
        mask = np.zeros(self.sites, dtype=np.int64)
        for k, support in enumerate(self.pool_support):
            mask[support] |= 1 << k
        return mask[self.stream_order("data")]

    def pool_completion(self) -> np.ndarray:
        """The stream position of the last data site in the support of each basis logical."""
        mask = self.pool_mask()
        return np.array(
            [int(np.flatnonzero((mask >> k) & 1).max()) for k in range(len(self.pool_support))]
        )

    def pool_done(self) -> np.ndarray:
        """Bit k of entry s is set when the support of basis logical k completes at position s."""
        done = np.zeros(self.sites, dtype=np.int64)
        for k, c in enumerate(self.pool_completion()):
            done[c] |= 1 << k
        return done

    def pool_schedule(self, period: int) -> dict[str, list[int]]:
        """The release schedule of bb_pool for frames `period` cycles apart; raise if it fails.

        bb_pool sends the sums of logical k in completion order (ties: lower k
        first), one every CPL = period // 12 cycles, at the earliest
        POOL_SEND_LAT cycles after position c_k. The check holds:

        - the first send of the next frame comes at least CPL after the last
          send of this one, so every frame has the same schedule;
        - logical k leaves before its next snapshot: r_k - c_k < period;
        - the recurrence of bb_tail closes before the next input of the same
          logical: tail_period_bound(hidden, CPL) <= period.

        Returns the completion positions c, the release order, and the send
        cycles r (by logical), counted from position 0 of the frame.
        """
        k_count = len(self.pool_support)
        cpl = period // k_count
        c = self.pool_completion()
        order = sorted(range(k_count), key=lambda k: (int(c[k]), k))
        r = [0] * k_count
        last = None
        for k in order:
            r[k] = (
                int(c[k]) + POOL_SEND_LAT
                if last is None
                else max(int(c[k]) + POOL_SEND_LAT, last + cpl)
            )
            last = r[k]
        if period + r[order[0]] - r[order[-1]] < cpl:
            raise ValueError(
                f"pool schedule at period {period}: the next frame's first send comes "
                f"{period + r[order[0]] - r[order[-1]]} cycles after the last send (< CPL {cpl})"
            )
        wait = max(r[k] - int(c[k]) for k in range(k_count))
        if wait >= period:
            raise ValueError(f"pool schedule at period {period}: a sum waits {wait} cycles")
        bound = tail_period_bound(self.hidden, cpl)
        if bound > period:
            raise ValueError(f"pool schedule at period {period}: the tail recurrence needs {bound}")
        return {"completion": [int(v) for v in c], "order": order, "send": r}

    # ---- checks ------------------------------------------------------------

    def validate(self) -> None:
        c, steps, depth, s = self.channels, self.steps, self.depth, self.sites
        shapes = {
            "embedding": (3, c),
            "c2d_neighbors": (s, SPACE_TAPS),
            "d2c_neighbors": (s, SPACE_TAPS),
            "depthwise_weight": (steps, c, 2, TIME_TAPS, SPACE_TAPS),
            "depthwise_rq": (steps, c),
            "expand_bias": (steps, self.expanded),
            "expand_rq": (steps, self.expanded),
            "contract_rq": (depth + 1, c),
            "pre_gru_weight": (self.mid, c),
            "pre_gru_bias": (self.mid,),
            "readout_bias": (1,),
            "dequant_scale": (1,),
        }
        for key in ("residual_skip_mult", "residual_skip_shift", "residual_mult"):
            shapes[key] = (depth, c)
        for key in ("residual_main_shift", "residual_offset", "residual_shift"):
            shapes[key] = (depth, c)
        for key, shape in shapes.items():
            if getattr(self, key).shape != shape:
                raise ValueError(f"{key} has shape {getattr(self, key).shape}, expected {shape}")
        for key in ("expand_w1", "expand_w2", "contract_w1", "contract_w2"):
            w = getattr(self, key)
            if w.shape[0] != steps:
                raise ValueError(f"{key} has {w.shape[0]} steps, expected {steps}")
            if np.any(w < -8) or np.any(w > 7):
                raise ValueError(f"{key} holds values outside signed INT4")
        if np.any(self.embedding[0] != 0):
            raise ValueError("embedding row 0 is the no-detector row and must be zero")
        if list(self.shifts) != [WIDE_SHIFT, WIDE_SHIFT]:
            raise ValueError(
                f"shifts must be [{WIDE_SHIFT}, {WIDE_SHIFT}], got {list(self.shifts)}"
            )
        for key in KEYS:
            value = getattr(self, key)
            if value.dtype == np.float32 and not np.all(np.isfinite(value)):
                raise ValueError(f"{key} must be finite")

        # Depthwise: 12 INT8 products per channel, then one DSP58 requant.
        dw = np.abs(self.depthwise_weight.astype(np.int64)).reshape(steps, c, 2, -1).sum(-1)
        if dw.max() * 128 >= 1 << (BB_DW_ACC_BITS - 1):
            raise ValueError(f"depthwise accumulator can reach {dw.max() * 128}")
        # The depthwise requant is a rounding shift (dw_channel), so it must be
        # a power of two up to 2**WIDE_SHIFT (shift 0: a plain clamp).
        checked_shifts(self.depthwise_rq, "depthwise_rq", WIDE_SHIFT)
        if self.leak_shift != LEAKY_SHIFT:
            raise ValueError(f"negative_slope_shift {self.leak_shift} is not {LEAKY_SHIFT}")
        checked_shifts(self.expand_rq, "expand_rq")
        checked_shifts(self.contract_rq, "contract_rq")

        # Monarch cores: the accumulators must fit ACC_BITS signed bits.
        for i in range(steps):
            e = monarch_bound(self.expand_w1[i], self.expand_w2[i], CODE_MAX)
            e = e + np.abs(self.expand_bias[i].astype(np.int64))
            k = monarch_bound(self.contract_w1[i], self.contract_w2[i], CODE_MAX)
            if max(e.max(), k.max()) >= 1 << (ACC_BITS - 1):
                raise ValueError(f"step {i}: a Monarch accumulator exceeds {ACC_BITS} bits")

        # Post-norm: 16-bit mantissas, the DSP58 A port, and the 58-bit sum.
        for key in ("residual_skip_mult", "residual_mult"):
            if np.any(np.abs(getattr(self, key).astype(np.int64)) >= 1 << (MANTISSA_BITS - 1)):
                raise ValueError(f"{key} must fit {MANTISSA_BITS} signed bits")
        shift = self.residual_shift.astype(np.int64)
        if np.any(shift < 1) or np.any(shift >= RESIDUAL_P_BITS):
            raise ValueError(f"residual_shift must be in [1, {RESIDUAL_P_BITS - 1}]")
        main_shift = self.residual_main_shift.astype(np.int64)
        skip_shift = self.residual_skip_shift.astype(np.int64)
        if np.any(main_shift > shift):
            raise ValueError("residual_main_shift must not exceed residual_shift")
        # The RTL computes p' = acc * Mm + (((x * Ms) << js) + C) >> jm and
        # code = clamp(p' >> (k - jm)), which equals the spec (post_norm FORM 1).
        for b in range(depth):
            i = 2 * b + 1
            acc = monarch_bound(self.contract_w1[i], self.contract_w2[i], CODE_MAX)
            if np.any(acc >= 1 << (RESIDUAL_A_BITS - 1)):
                raise ValueError(
                    f"block {b}: the contract accumulator exceeds {RESIDUAL_A_BITS} bits"
                )
            rest = np.right_shift(
                np.left_shift(
                    128 * np.abs(self.residual_skip_mult[b].astype(np.int64)), skip_shift[b]
                )
                + np.abs(self.residual_offset[b]),
                main_shift[b],
            )
            p = acc * np.abs(self.residual_mult[b].astype(np.int64)) + rest + 1
            if np.any(p >= 1 << (RESIDUAL_P_BITS - 1)):
                raise ValueError(f"block {b}: |p| can reach {p.max()}")

        # Banks and the pool.
        self.read_tables(self.c2d_neighbors, "check", "data")
        self.read_tables(self.d2c_neighbors, "data", "check")
        support = self.pool_support
        if support.shape[0] != 12 or support.min() < 0 or support.max() >= s:
            raise ValueError("pool_support must list 12 logicals of data sites")
        if (
            self.gru_weight_ih.shape != (3 * self.hidden, self.mid)
            or self.gru_weight_hh.shape[0] != 3 * self.hidden
        ):
            raise ValueError("GRU shapes do not match the widths")
        for name, n in (
            ("width", c),
            ("pre-GRU width", self.mid),
            ("GRU hidden size", self.hidden),
        ):
            if n < 2 or n % 2:
                raise ValueError(
                    f"the {name} {n} must be even: the FP32 sum trees fuse their first level"
                )

    @property
    def leak_shift(self) -> int:
        """The leak shift of the expand activation."""
        return int(self.arrays["negative_slope_shift"][0])

    @property
    def hidden(self) -> int:
        return self.gru_weight_hh.shape[1]

    @property
    def pre_gru_folded(self) -> np.ndarray:
        """The pre-GRU weight with the dequant scale folded in: ftz(fl(scale * W)).

        The RTL tail reads x0 = fp32(sum) and this weight, as
        the BB tail of the NumPy reference (cascade.model.quant.reference) does.
        """
        return ftz(self.pre_gru_weight * self.dequant_scale[0])

    @property
    def mid(self) -> int:
        """Output width of the pre-GRU Linear, the GRU input width."""
        return self.pre_gru_weight.shape[0]

    def save(self, path: Path) -> None:
        np.savez(
            path,
            decoder=np.array("bb"),
            code=np.array([self.l, self.m], dtype=np.int32),
            **self.arrays,
        )


# ---- SystemVerilog package ---------------------------------------------------


def _case_function(
    name: str, ret: str, index: str, values, width: int, no_inline: bool = False
) -> str:
    """A function that returns entry `index` of `values` as a `width`-bit literal."""
    return package.case_function(
        name, ret, index, package.hex_rows(values, width), no_inline=no_inline
    )


def _rows(matrix: np.ndarray) -> list[int]:
    """Each row of a float32 matrix as one integer, column c in bits [32c +: 32]."""
    words = np.ascontiguousarray(matrix, dtype=np.float32).view(np.uint32)
    return [int.from_bytes(row.astype("<u4").tobytes(), "little") for row in words]


def _render_package(p: BBParameters, latencies: dict[str, int], dw_pad: int) -> str:
    c, steps = p.channels, p.steps
    check_bank, check_addr = p.site_bank("check")
    data_bank, data_addr = p.site_bank("data")
    addr_w = max(1, int(np.ceil(np.log2(p.bank_depth))))
    c2d_read, c2d_tap = p.read_tables(p.c2d_neighbors, "check", "data")
    d2c_read, d2c_tap = p.read_tables(p.d2c_neighbors, "data", "check")
    # Type and residue {tau, r} of the output site at each stream position.
    c2d_out = [int(t) << 2 | int(r) for t, r in zip(*p.type_residue("data"))]
    d2c_out = [int(t) << 2 | int(r) for t, r in zip(*p.type_residue("check"))]
    starts = _starts(p)
    # Frames start at least BB_S cycles apart (one site per clock).
    order = p.pool_schedule(p.sites)["order"]
    next_logical = [0] * len(order)
    for i, k in enumerate(order):
        next_logical[k] = order[(i + 1) % len(order)]

    def packed_reads(read):
        # Entry s: bank j's address in bits [addr_w*j +: addr_w].
        return [sum(int(a) << (addr_w * j) for j, a in enumerate(row)) for row in read]

    expand_shift = checked_shifts(p.expand_rq, "expand_rq")
    contract_shift = checked_shifts(p.contract_rq, "contract_rq")
    expand_add = requant_adds(p.expand_bias, p.expand_rq)
    contract_add = requant_adds(0, p.contract_rq)
    # Contract requant table for every step; d2c steps hold zeros (no requant).
    contract_shift_all = np.zeros((steps, c), dtype=np.uint8)
    contract_add_all = np.zeros((steps, c), dtype=np.int32)
    for row, i in enumerate(p.c2d_steps):
        contract_shift_all[i] = contract_shift[row]
        contract_add_all[i] = contract_add[row]
    residual_offset = p.residual_offset.astype(np.int64)

    # Depthwise weights per bank: [step][channel][type][residue][time][bank].
    dw_bank = np.zeros((steps, c, 2, 3, TIME_TAPS, BANKS), dtype=np.int8)
    for i in range(steps):
        tap = c2d_tap if i % 2 == 0 else d2c_tap
        for t in range(2):
            for r in range(3):
                dw_bank[i, :, t, r] = p.depthwise_weight[i, :, t][:, :, tap[t, r]]

    dw_bits = 2 * 3 * TIME_TAPS * BANKS * 8
    dw_kernels = [
        int.from_bytes(k.astype(np.int8).tobytes(), "little")
        for k in dw_bank.reshape(steps * c, -1)
    ]
    dw_shift = requant_shifts(p.depthwise_rq)
    if np.any((dw_shift < 0) | (dw_shift > BB_DW_ACC_BITS)):
        raise ValueError(f"a depthwise requant has a shift outside [0, {BB_DW_ACC_BITS}]")
    tables = {**p.arrays, "pre_gru_weight": p.pre_gru_folded}
    constants = "\n".join(
        [
            *package.shared_tables(
                tables,
                steps,
                dw_shift.astype(np.int8),
                expand_add.astype(np.int32),
                expand_shift.astype(np.uint8),
                residual_offset,
            ),
            package.packed_constant("CONTRACT_RQ_ADD_TABLE", contract_add_all),
            package.packed_constant("CONTRACT_RQ_SHIFT_TABLE", contract_shift_all),
            package.packed_constant("RESIDUAL_SKIP_MULT_TABLE", p.residual_skip_mult),
        ]
    )
    expand_lat = package.case_function(
        "monarch_expand_lat", "int", "step", [latencies[f"monarch_e{i}"] for i in range(steps)], "0"
    )
    contract_lat = package.case_function(
        "monarch_contract_lat",
        "int",
        "step",
        [latencies[f"monarch_c{i}"] for i in range(steps)],
        "0",
    )
    return f"""{package.header("cascade.fpga.gen.bb")}  // ---- Shape -----------------------------------------------------------------
  localparam int PARAM_CHANNELS = {c};
  localparam int PARAM_NUM_EMBEDDINGS = {len(p.embedding)};
  localparam int PARAM_NUM_LAYERS = {steps};      // half-steps with the head
  localparam int PARAM_GRU_INPUT = {p.mid};       // pre-GRU Linear output, the GRU input
  localparam int PARAM_GRU_HIDDEN = {p.hidden};
  // Channels, the width of one packed INT8 site, and the expanded channels.
  localparam int H = PARAM_CHANNELS;
  localparam int PIX_W = H * ACT_W;
  localparam int EXP_CH = {p.expanded};
  localparam int BB_L = {p.l};
  localparam int BB_M = {p.m};
  localparam int BB_S = {p.sites};                // sites per frame
  localparam int BB_HALF = {p.sites // 2};             // sites per type
  localparam int BB_DEPTH = {p.depth};             // blocks
  localparam int BB_LOGICALS = {len(p.pool_support)};
  localparam int BB_BANKS = {BANKS};
  localparam int BB_BANK_DEPTH = {p.bank_depth};
  localparam int BB_ADDR_W = {addr_w};
  localparam int EXPAND_LEAK_SHIFT = {p.leak_shift};     // expand activation: 0 = ReLU
  localparam int MONARCH_ACC_W = {ACC_BITS};         // Monarch accumulators
  localparam int BB_DW_ACC_W = {BB_DW_ACC_BITS};
  localparam int BB_DW_PAD = {dw_pad};              // registers after the depthwise requant
  localparam int RESIDUAL_A_W = {RESIDUAL_A_BITS};

  // Latency of the expand core and of the contract core of each step.
{expand_lat}
{contract_lat}
{constants}

  // ---- Frame banks -----------------------------------------------------------
  // Stream order: fold. The site at position s of a check frame goes
  // to bank bb_check_bank(s) at bb_check_addr(s); of a data frame, to
  // bb_data_bank(s) at bb_data_addr(s).
{_case_function("bb_check_bank", "logic [2:0]", "s", check_bank, 3)}
{_case_function("bb_check_addr", f"logic [{addr_w - 1}:0]", "s", check_addr, addr_w)}
{_case_function("bb_data_bank", "logic [2:0]", "s", data_bank, 3)}
{_case_function("bb_data_addr", f"logic [{addr_w - 1}:0]", "s", data_addr, addr_w)}
  // The output site at position s reads bank j at bits [BB_ADDR_W*j +: BB_ADDR_W].
{_case_function("bb_c2d_read", f"logic [{BANKS * addr_w - 1}:0]", "s", packed_reads(c2d_read), BANKS * addr_w)}
{_case_function("bb_d2c_read", f"logic [{BANKS * addr_w - 1}:0]", "s", packed_reads(d2c_read), BANKS * addr_w)}
  // {{type, residue (x + y) mod 3}} of the output site at position s.
{_case_function("bb_c2d_out", "logic [2:0]", "s", c2d_out, 3)}
{_case_function("bb_d2c_out", "logic [2:0]", "s", d2c_out, 3)}
  // A half-step starts its output frame when input position START arrives:
  // the offset D of start_offset (early start).
  localparam int BB_C2D_START = {starts["c2d"]};
  localparam int BB_D2C_START = {starts["d2c"]};
  // Bit k: the data site at position s is in the support of basis logical k.
{_case_function("bb_pool_mask", f"logic [{len(p.pool_support) - 1}:0]", "s", p.pool_mask(), len(p.pool_support))}
  // Bit k: the support of basis logical k completes at position s.
{_case_function("bb_pool_done", f"logic [{len(p.pool_support) - 1}:0]", "s", p.pool_done(), len(p.pool_support))}
  // The pool sends the logicals in completion order: {", ".join(str(k) for k in order)}.
  // BB_POOL_FIRST is the first; bb_pool_next(k) follows k.
  localparam int BB_POOL_FIRST = {order[0]};
{_case_function("bb_pool_next", "logic [3:0]", "k", next_logical, 4)}
  // ---- Tables ----------------------------------------------------------------
  // Depthwise kernel of one channel of one step, per bank: the weight of
  // target type tau, residue r, time tap tt (0 = newer frame), and bank j is
  // bits [((((tau*3 + r)*2 + tt)*BB_BANKS + j)*8 +: 8]. One case per kernel
  // keeps elaboration fast.
{_case_function("bb_dw_kernel_flat", f"logic [{dw_bits - 1}:0]", "index", dw_kernels, dw_bits)}
  function automatic logic [{dw_bits - 1}:0] bb_dw_kernel(input int step, input int ch);
    return bb_dw_kernel_flat(step*H + ch);
  endfunction

{package.EMBEDDING_FUNCTION}
{package.DW_SHIFT_FUNCTION}
{package.monarch_requant_functions(p.expanded)}
  // Contract requants of the c2d half-steps, [step][channel]: q = clamp((acc + add) >>> shift).
  // The d2c steps hold zeros.
  function automatic logic signed [31:0] decoder_contract_rq_add(input int step, input int ch);
    return $signed(CONTRACT_RQ_ADD_TABLE[(step*H + ch)*32 +: 32]);
  endfunction

  function automatic int decoder_contract_rq_shift(input int step, input int ch);
    return int'(CONTRACT_RQ_SHIFT_TABLE[(step*H + ch)*8 +: 8]);
  endfunction

{package.residual_functions("RESIDUAL_SKIP_MULT_TABLE", MANTISSA_BITS)}
{package.tail_weight_functions("PARAM_GRU_INPUT")}
{package.LUT_FRACS}  // FP32 tail rows as case ROMs: row r packs column c in bits [32c +: 32].
  // Each chain cell of bb_tail reads its column of a row, with a runtime
  // row index, into a register. The pre-GRU rows hold W_p' (the dequant
  // scale folded in). Verilator keeps each row function as one function,
  // not one inlined copy per cell.
{_case_function("bb_pre_gru_row", f"logic [{32 * c - 1}:0]", "r", _rows(p.pre_gru_folded), 32 * c, True)}
{_case_function("bb_pre_gru_bias", "logic [31:0]", "r", p.pre_gru_bias.view(np.uint32), 32)}
{_case_function("bb_gru_wih_row", f"logic [{32 * p.mid - 1}:0]", "r", _rows(p.gru_weight_ih), 32 * p.mid, True)}
{_case_function("bb_gru_bih_row", "logic [31:0]", "r", p.gru_bias_ih.view(np.uint32), 32)}
{_case_function("bb_gru_whh_row", f"logic [{32 * p.hidden - 1}:0]", "r", _rows(p.gru_weight_hh), 32 * p.hidden, True)}
{_case_function("bb_gru_bhh_row", "logic [31:0]", "r", p.gru_bias_hh.view(np.uint32), 32)}
  localparam logic [{32 * p.hidden - 1}:0] BB_READOUT_ROW = {32 * p.hidden}'h{_rows(p.readout_weight[None])[0]:0{8 * p.hidden}x};
{package.lut_function("sig_lut")}
{package.lut_function("tanh_lut")}
{package.FOOTER}"""


def _fold_order(l: int, m: int, kind: str) -> np.ndarray:
    """The folded column sweep: model site at each stream position of a frame of `kind`.

    Site (a, b) of type t sits at doubled column u = 2a + FOLD_SHIFT[kind][t]
    mod 2l. Positions run by min(u, 2l - u), then the side of the fold, the
    type, and b. Each type's shift centres it on its stencil, so the
    neighbors of an output site lie within about 1.5 columns of it.
    """
    if (l, m) != (12, 6):
        raise ValueError("the fold shifts are those of the [[144,12,12]] code")
    keys = []
    for t in range(2):
        for a in range(l):
            for b in range(m):
                u = (2 * a + FOLD_SHIFT[kind][t]) % (2 * l)
                keys.append(((min(u, 2 * l - u), 0 if u < l else 1, t, b), t * l * m + a * m + b))
    keys.sort()
    return np.array([s for _, s in keys], dtype=np.int64)


def _starts(p: BBParameters) -> dict[str, int]:
    """START of the c2d and d2c half-steps (input positions; see the package): the early start."""
    d = {
        "c2d": p.start_offset(p.c2d_neighbors, "check", "data"),
        "d2c": p.start_offset(p.d2c_neighbors, "data", "check"),
    }
    # The site at input position k lands in the frame buffer 2 cycles after
    # it arrives; output position j reads at least 1 cycle after position
    # START arrives (bb_half_step). START = D covers both.
    return {k: min(v, p.sites - 1) for k, v in d.items()}


class BBDesign(Design):
    """The BB decoder: check/data half-steps over banked frames, the pool, the FP32 tail."""

    generator = "cascade.fpga.gen.bb"
    default_out = generated_dir("bb")

    options = (
        "export",
        "gen_dir",
        "jobs",
        "split",
        "round_cycles",
        "slr_split",
        "slr_split_b",
        "slr_order",
        "slr_order_b",
    )
    required = ("export",)

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--dw-pad",
            type=int,
            default=0,
            help="registers between the depthwise requant and the Monarch input (default %(default)s)",
        )
        parser.add_argument(
            "--sll-spread-b",
            type=int,
            default=1,
            help="part b: split the data bits of each SLR crossing over K column groups of the edge "
            "rows (default %(default)s)",
        )

    def load(self) -> None:
        args = self.args
        if args.dw_pad < 0:
            self.parser.error("--dw-pad must be 0 or more")
        self.params = BBParameters.load(args.export)
        if args.round_cycles is None:
            args.round_cycles = self.params.sites
        if args.round_cycles < self.params.sites:
            self.parser.error(
                f"--round-cycles must be at least the {self.params.sites} sites of a frame"
            )
        if args.split is not None and not 0 < args.split < self.params.steps:
            self.parser.error(f"--split takes a half-step from 1 to {self.params.steps - 1}")
        b_options = args.slr_split_b or args.slr_order_b != "up" or args.sll_spread_b != 1
        if b_options and (args.split is None or not args.slr_split):
            self.parser.error(
                "--slr-split-b, --slr-order-b and --sll-spread-b need --split and --slr-split"
            )
        if args.split is not None and bool(args.slr_split) != bool(args.slr_split_b):
            self.parser.error("--split takes --slr-split and --slr-split-b together")
        if args.slr_order != "up" and not args.slr_split:
            self.parser.error("--slr-order needs --slr-split")

    def write_data(self, staging: Path) -> None:
        params = self.params
        params.save(staging / "params.npz")
        # The co-simulation streams the codes and compares the probes in this order.
        np.savez(
            staging / "stream_order.npz",
            check=params.stream_order("check"),
            data=params.stream_order("data"),
        )

    def core_specs(self) -> list[cores.CoreSpec]:
        p = self.params
        c, e = p.channels, p.expanded
        specs = []
        for i in range(p.steps):
            specs.append(cores.CoreSpec(f"monarch_e{i}", p.expand_w1[i], p.expand_w2[i], c, e))
            specs.append(cores.CoreSpec(f"monarch_c{i}", p.contract_w1[i], p.contract_w2[i], e, c))
        return specs

    def select_shape(self) -> tuple[int, int, int, int]:
        return self.params.steps, self.params.channels, self.params.expanded, 8

    def package_section(self, latencies: dict[str, int]) -> str:
        return _render_package(self.params, latencies, self.args.dw_pad)

    def floorplan_options(self) -> dict:
        args = self.args
        return {"design": "bb", "split": args.split, "slr_split": args.slr_split, "slr_split_b": args.slr_split_b,
                "slr_order": args.slr_order, "slr_order_b": args.slr_order_b, "sll_spread_b": args.sll_spread_b}  # fmt: skip

    def record(self) -> dict:
        args, params = self.args, self.params
        return {
            "code": [params.l, params.m],
            "channels": params.channels,
            "expanded": params.expanded,
            "depth": params.depth,
            "starts": _starts(params),
            "split": args.split,
            "round_cycles": args.round_cycles,
            "dw_pad": args.dw_pad,
            "slr_split": list(args.slr_split) if args.slr_split else None,
            "slr_split_b": list(args.slr_split_b) if args.slr_split_b else None,
            "slr_order": args.slr_order,
            "slr_order_b": args.slr_order_b,
            "sll_spread_b": args.sll_spread_b,
        }


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    generate(BBDesign(), argv, prog)


if __name__ == "__main__":
    main()
