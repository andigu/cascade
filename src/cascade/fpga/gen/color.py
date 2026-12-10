"""Generate the color decoder's RTL constant package and Monarch cores.

    python -m cascade.fpga.gen.color --export EXPORT.npz [--gen-dir DIR] [--slr-split 4,4,3]
                             [--split K --slr-split-b 2,2,2,1]

The input is a color export (the integer export of cascade.export, docs/integer_spec.md).
The output directory (default BUILD/gen/color, cascade.fpga.BUILD) holds:

    params.npz              the export (the co-simulation reads it)
    stream_order.npz        the tile at each position of a frame
    decoder_params_pkg.sv   constants, ROMs and core latencies for the RTL
    cores/                  the da4ml cores of every step (monarch_e{L},
                            monarch_c{L}, monarch_he, monarch_hc) and
                            select/monarch_select.v
    floorplan*.json         the floorplan data of each chip (cascade/fpga/gen/floorplan.py)
    manifest.json           the inputs and tool versions of this run

The package defines the symbols of the decoder_params_pkg contract, which the
shared modules of cascade/fpga/rtl/common read (`monarch`, `post_norm`, `gru_cell`,
`linear_readout`). docs/fpga.md describes the design.

Stream order. The tiles stream in a row-major order on the tile lattice, the
candidate order with the smallest bandwidth L: every trunk neighbour of the tile at position e sits at a position in
[e - L, e + L].

Frame banks. Tile (a, b) in axial coordinates goes to bank (a + 2b) mod 7.
The 7 offsets 0, ±(1, 0), ±(0, 1), ±(1, 1) give 7 different residues, so a
tile and its 6 neighbours sit in 7 different banks, and the bank of trunk
tap j is the tile's bank plus a fixed offset. Bank b of output position e
holds the tap j with offset (b - colour(e)) mod 7, where colour(e) is the
bank of the tile itself (`ColorLayout.bank_tap`).

Cycles per site. The trunk takes one site every COLOR_II = 4 cycles, or 1
(--ii). The frame memory stores each word as COLOR_II slices of C / COLOR_II
channels, the depthwise runs channel-serial, and the Monarch cores take
signed 8 / COLOR_II-bit lanes, one slice of every channel per cycle, most
significant first. A slice of an INT8 code x is signed for the top bits and
unsigned below; the RTL feeds an unsigned slice u as u - 2^(b-1), so the
cores see x - k with k = 2^(b-1) (1 + 2^b + ...) summed over the unsigned
slices (42 at 2-bit slices). The Monarch sums then lack k M(1). The
generator folds k M(1) of the expand into its requant add, and k M(1) of the
contract into the post-norm offset (`serial_offsets`). At COLOR_II = 1 a
slice is the whole INT8 code and k = 0.

Tail engines. The FP32 tail runs gru_cell with its W_ih products off the
recurrence (H_LANES > 0). The generator picks the phase P engines
(P_ENGINES, at most 3) and the phase H lanes (H_LANES, a power of 2 that
divides the hidden size) with the fewest DSPFP32s that reach the smallest
round, or that fit --round-cycles. With --tail-ih-on-p, a tail with 3
phase P engines may also run the W_ih rows on them (gru_cell IH_ON_P).
--tail-engines and --tail-lanes fix the engines and the lanes.

Fast recurrence. --tail-fast-loop fuses two pairs of elementwise
multiply-adds and finds the table indices in fabric (gru_cell ELEM_FUSE,
LUT_FAST): the elementwise pipeline takes 4 L + 8 cycles, not 6 L + 2 (L + 3),
at L = 4 cycles per DSPFP32 operation (fp32_pkg::FP_LAT).
--tail-opnd-reg registers the operands of the phase P engines (gru_cell
OPND_REG): one cycle more latency, the same round minimum.

Two FPGAs. With --split K, the decoder runs on two FPGAs (color_top
LAYER_LO, LAYER_HI): part a holds the controller, the embedding and trunk
layers 0 to K - 1; part b holds layers K to L - 1, the head and the tail.
--slr-split gives part a's layers per SLR (summing to K), --slr-split-b part
b's (summing to L - K). A last count of 0 in --slr-split-b puts the head and
the tail alone in that SLR. The package holds part b's SLR boundaries
(PARAM_B_SLR*_LAYER) and the head's SLR (PARAM_HEAD_SLR).

Head schedule. Data qubit i is ready when its last tile of the current
round has arrived. The data qubits fire in order of readiness, at least
HEAD_FOLD + 1 cycles apart (`folded_layer` reads its input for that long).
The generator takes the largest fold that fits the round. When the fires
of that fold end after the next frame starts, they spill into the next
round (COLOR_HEAD_SPILL), up to HEAD_FOLD + 1 cycles before its first fire.
--head-fold N fixes the fold.

Head select. Each fire selects the tiles of its window by one-hot selects,
in groups of up to 7 tiles. --head-binary-sel selects them by binary index
instead (PARAM_HEAD_BINARY_SEL).
"""

from __future__ import annotations

import argparse
import itertools
import shutil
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
    MONARCH_REQUANT_LAT,
    RESIDUAL_M_BITS,
    WIDE_SHIFT,
    check_residual_ports,
    checked_shifts,
    monarch_apply,
    monarch_bound,
)
from .split import slr_boundaries, split_boundaries
from .tail import tail_dspfp, tail_round_cycles

TILE_CODES = 9
TRUNK_TAPS = 7  # the tile and its 6 neighbours
BANKS = 7  # frame banks: a tile and its 6 neighbours sit in 7 different banks
TIME_TAPS = 3
HEAD_TAPS = 3  # the 3 tiles of a data qubit
HEAD_TIME_TAPS = 2
# The depthwise sum of the trunk: 21 INT8 products (color_pkg COLOR_DW_ACC_W).
COLOR_DW_ACC_BITS = 24


# Phase P engine counts and phase H lane counts of the tail that the
# generator tries (gru_cell P_ENGINES and H_LANES). IH_ON_P needs 3 engines.
TAIL_ENGINES = (1, 2, 3)
TAIL_LANES = (1, 2, 4, 8)

# Cycles from the arrival of a tile at the head to the first fire that may
# read it (color_head): the input register, the slot register, and the write.
HEAD_LAG = 3


def axial(coords: np.ndarray) -> np.ndarray:
    """Axial lattice coordinates (a, b) of brick coordinates (x, y).

    The 6 neighbours of a tile are at (a, b) + ±(1, 0), ±(0, 1), ±(1, 1).
    """
    c = (coords[:, 0] + 1) // 2
    y = coords[:, 1]
    return np.stack([(c + y) // 2, (y - c) // 2], axis=1)


def stream_order(coords: np.ndarray, neighbors: np.ndarray) -> tuple[np.ndarray, int]:
    """Return the tile at each frame position and the bandwidth L of that order.

    The candidates are the row-major orders of the lattice after each
    unimodular map with entries in [-2, 2], and the layout order. Ties keep
    the first candidate.
    """
    ab = axial(coords)
    candidates = [np.arange(len(coords))]
    for p, q, r, s in itertools.product(range(-2, 3), repeat=4):
        if abs(p * s - q * r) == 1:
            rows, cols = r * ab[:, 0] + s * ab[:, 1], p * ab[:, 0] + q * ab[:, 1]
            candidates.append(np.lexsort((cols, rows)))
    best = None
    for order in candidates:
        pos = np.empty(len(order), dtype=np.int64)
        pos[order] = np.arange(len(order))
        valid = neighbors >= 0
        span = np.abs(pos[np.where(valid, neighbors, 0)] - pos[:, None])[valid].max()
        if best is None or span < best[1]:
            best = (order, int(span))
    return best


def slice_offset(ii: int) -> int:
    """k with x = sum_j 2^(b j) s_j + k, for the slices s_j that the cores see (b = 8 / ii).

    The top slice is the signed top bits of x. Each lower slice u is fed as
    u - 2^(b-1); k sums 2^(b-1) 2^(b j) over the lower slices.
    """
    b = 8 // ii
    return sum((1 << (b - 1)) << (b * j) for j in range(ii - 1)) if ii > 1 else 0


def serial_offsets(arrays: dict[str, np.ndarray], ii: int) -> tuple[np.ndarray, np.ndarray]:
    """k M(1) of every trunk expand (depth, E) and contract (depth, C) Monarch pair.

    The serial cores see x - k (module docstring), so the RTL accumulators
    fall short of M(x) by k M(1).
    """
    depth, c = arrays["depthwise_weight"].shape[:2]
    k = slice_offset(ii)
    ones_c, ones_e = np.ones(c, dtype=np.int64), np.ones(2 * c, dtype=np.int64)
    k_e = np.stack(
        [
            k * monarch_apply(arrays["expand_w1"][i], arrays["expand_w2"][i], ones_c)
            for i in range(depth)
        ]
    )
    k_c = np.stack(
        [
            k * monarch_apply(arrays["contract_w1"][i], arrays["contract_w2"][i], ones_e)
            for i in range(depth)
        ]
    )
    return k_e, k_c


def folded_residual_offset(arrays: dict[str, np.ndarray], k_c: np.ndarray) -> np.ndarray:
    """The post-norm offset C with k M(1) of the contract folded in.

    t = (x << j) + ((acc - k M(1)) << a) is short by k M(1) << a, so C gains
    M (k M(1) << a). The function checks the DSP58 ranges of post_norm.
    """
    mult = arrays["residual_mult"].astype(np.int64)
    a = arrays["residual_main_shift"].astype(np.int64)
    offset = arrays["residual_offset"].astype(np.int64) + mult * np.left_shift(k_c, a)
    depth = len(mult)
    for i in range(depth):
        acc = monarch_bound(arrays["contract_w1"][i], arrays["contract_w2"][i], CODE_MAX) + np.abs(
            k_c[i]
        )
        if acc.max() >= 1 << (ACC_BITS - 1):
            raise ValueError(f"layer {i}: a serial contract sum exceeds {ACC_BITS} bits")
        check_residual_ports(acc, arrays["residual_skip_shift"][i], a[i], mult[i], offset[i],
                             f"layer {i}")  # fmt: skip
    return offset


def head_schedule(ready: np.ndarray, fold: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the fire order of the data qubits and the cycle of each fire.

    `ready` is the cycle at which the last current-round tile of each data
    qubit arrives. A fire comes HEAD_LAG cycles after that tile, and at least
    fold + 1 cycles after the fire before it.
    """
    order = np.argsort(ready, kind="stable")
    cycles = []
    for i in order:
        start = ready[i] + HEAD_LAG
        cycles.append(start if not cycles else max(start, cycles[-1] + fold + 1))
    return order, np.array(cycles, dtype=np.int64)


def head_round_cycles(fire_cycle: np.ndarray, fold: int) -> tuple[int, int]:
    """Fewest cycles per round for a head schedule: without a spill, and with one.

    Without a spill, the window of the last fire loads (one cycle after the
    fire) before the next frame's first write. With a spill (color_head
    COLOR_HEAD_SPILL), the last fire comes fold + 1 cycles before the next
    round's first fire.
    """
    return int(fire_cycle[-1]) + 3, int(fire_cycle[-1] - fire_cycle[0]) + fold + 1


class ColorLayout:
    """The stream order, the trunk address ROM, and the head schedule of an export."""

    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        round_cycles: int | None = None,
        ii: int = 4,
        tail_ih_on_p: bool = False,
        tail_fast_loop: bool = False,
        head_fold: int | None = None,
        tail_engines: int | None = None,
        tail_lanes: int | None = None,
    ):
        self.ii = ii
        self.n = len(arrays["trunk_neighbors"])
        self.channels = arrays["embedding"].shape[1]
        nbr = arrays["trunk_neighbors"].astype(np.int64)
        assert np.array_equal(nbr[:, 0], np.arange(self.n)), "trunk tap 0 must be the tile itself"
        self.order, self.bandwidth = stream_order(arrays["tile_coords"], nbr)
        self.pos = np.empty(self.n, dtype=np.int64)
        self.pos[self.order] = np.arange(self.n)
        # Trunk tap j of position e reads position nbr_pos[e, j]; -1 reads zero.
        tiles = nbr[self.order]
        self.nbr_pos = np.where(tiles >= 0, self.pos[np.where(tiles >= 0, tiles, 0)], -1)

        # Frame banks: the bank and the address in it of each position, and of
        # each position the address that every bank reads (-1: no tile).
        ab = axial(arrays["tile_coords"])[self.order]
        self.bank = (ab[:, 0] + 2 * ab[:, 1]) % BANKS
        self.bank_addr = np.zeros(self.n, dtype=np.int64)
        for b in range(BANKS):
            members = np.flatnonzero(self.bank == b)
            self.bank_addr[members] = np.arange(len(members))
        self.bank_depth = int(np.bincount(self.bank, minlength=BANKS).max())
        offsets = {}
        for e in range(self.n):
            for j, p in enumerate(self.nbr_pos[e]):
                if p >= 0:
                    offsets.setdefault(j, set()).add(int((self.bank[p] - self.bank[e]) % BANKS))
        if len(offsets) != TRUNK_TAPS or any(len(v) != 1 for v in offsets.values()):
            raise ValueError(
                f"the bank of a trunk tap is not the tile's bank plus a fixed offset: {offsets}"
            )
        tap_offset = [offsets[j].pop() for j in range(TRUNK_TAPS)]
        if sorted(tap_offset) != list(range(BANKS)):
            raise ValueError(f"the 7 trunk taps do not fall in 7 different banks: {tap_offset}")
        # bank_tap[o] is the trunk tap whose bank is the tile's bank plus o.
        self.bank_tap = np.argsort(tap_offset)
        self.read_addr = np.full((self.n, BANKS), -1, dtype=np.int64)
        for e in range(self.n):
            for j, p in enumerate(self.nbr_pos[e]):
                if p >= 0:
                    self.read_addr[e, self.bank[p]] = self.bank_addr[p]

        head_tiles = arrays["head_tiles"].astype(np.int64)
        self.head_pos = self.pos[head_tiles]
        hn = arrays["head_neighbors"].astype(np.int64)
        self.head_neighbors = hn
        self.head_type = arrays["head_target_type"].astype(np.int64)
        self.weight = len(hn)
        # A site of position e reaches the head ii * e cycles after position 0.
        ready = ii * np.array([self.head_pos[row[row >= 0]].max() for row in hn])

        # The head fold: a divisor of C of at most 8 cycles per data qubit.
        # The largest fold that fits the round wins (fewest DSPs); the fires
        # spill into the next round only when they must (head_round_cycles).
        # head_fold fixes the fold. A fold that fits the round without a
        # spill then gets no spill.
        # A frame takes ii N cycles. The last read of word p of round t - 1
        # comes from output p + L, ii (p + 2 L) + 4 cycles after frame t + 1
        # starts. The write of p in frame t + 2 lands R + ii p + 4 cycles after
        # it (color_layer). So R > 2 ii L, and a margin.
        # The tail engines and lanes: the fewest DSPFP32s that reach the
        # smallest round, or that fit round_cycles if it is given. With
        # tail_ih_on_p, the tails with 3 engines run W_ih on them (gru_cell
        # IH_ON_P). tail_engines and tail_lanes fix the engines and the lanes.
        hidden = arrays["gru_weight_hh"].shape[1]
        self.tail_fast_loop = tail_fast_loop
        tails = sorted(
            (
                (e, k, p)
                for e in TAIL_ENGINES
                for k in TAIL_LANES
                for p in ((False, True) if tail_ih_on_p and e == 3 else (False,))
                if hidden % k == 0 and tail_engines in (None, e) and tail_lanes in (None, k)
            ),
            key=lambda t: tail_dspfp(self.channels, hidden, *t, tail_fast_loop),
        )
        if not tails:
            raise ValueError(
                f"no tail has {tail_engines} engines and {tail_lanes} lanes: the engines are "
                f"{TAIL_ENGINES}, the lanes {TAIL_LANES} and divide G = {hidden}"
            )
        folds = [f for f in range(8, 1, -1) if self.channels % f == 0]
        if head_fold is not None:
            if head_fold not in folds:
                raise ValueError(
                    f"head fold {head_fold} is not a divisor of C = {self.channels} in 2 to 8"
                )
            folds = [head_fold]
        schedules = {f: head_schedule(ready, f) for f in folds}
        need = {}
        for tail in tails:
            min_round = max(
                ii * self.n,
                2 * ii * self.bandwidth + 6,
                tail_round_cycles(self.channels, hidden, *tail, tail_fast_loop),
            )
            for f in folds:
                need[tail, f] = max(min_round, min(head_round_cycles(schedules[f][1], f)))
        fewest = min(need.values())
        target = fewest if round_cycles is None else round_cycles
        fits = [t for t in tails if any(need[t, f] <= target for f in folds)]
        if not fits:
            raise ValueError(f"round_cycles {round_cycles} is below the {fewest} the design needs")
        self.tail_engines, self.tail_lanes, self.tail_ih_on_p = fits[0]
        self.tail_dspfp = tail_dspfp(self.channels, hidden, *fits[0], tail_fast_loop)
        self.head_fold = next(f for f in folds if need[fits[0], f] <= target)
        self.fire_order, self.fire_cycle = schedules[self.head_fold]
        self.round_cycles = target
        self.head_spill = head_round_cycles(self.fire_cycle, self.head_fold)[0] > target

    def save(self, path: Path) -> None:
        np.savez(
            path, order=self.order, fire_order=self.fire_order, fire_cycle=self.fire_cycle,
            nbr_pos=self.nbr_pos, head_pos=self.head_pos, bank=self.bank,
            bank_addr=self.bank_addr, read_addr=self.read_addr,
        )  # fmt: skip


def validate(arrays: dict[str, np.ndarray]) -> None:
    """Check the export against the RTL: shapes, power-of-two requants, and accumulator widths."""
    if str(arrays["decoder"]) != "color":
        raise ValueError(f"a {arrays['decoder']} export is not a color export")
    if int(arrays["negative_slope_shift"][0]) != LEAKY_SHIFT:
        raise ValueError(f"negative_slope_shift must be {LEAKY_SHIFT}")
    if int(arrays["shifts"][0]) != WIDE_SHIFT or int(arrays["shifts"][1]) != WIDE_SHIFT:
        raise ValueError(f"the RTL takes requant shifts of {WIDE_SHIFT}")
    depth, c = arrays["depthwise_weight"].shape[:2]
    if arrays["depthwise_weight"].shape != (depth, c, 1, TIME_TAPS, TRUNK_TAPS):
        raise ValueError(
            f"depthwise_weight must be (depth, C, 1, 3, 7), got {arrays['depthwise_weight'].shape}"
        )
    if arrays["head_depthwise_weight"].shape != (c, 2, HEAD_TIME_TAPS, HEAD_TAPS):
        raise ValueError("head_depthwise_weight must be (C, 2, 2, 3)")
    if arrays["embedding"].shape != (TILE_CODES, c) or np.any(arrays["embedding"][0]):
        raise ValueError("embedding must be (9, C) with row 0 zero")
    for name in ("depthwise_rq", "expand_rq", "contract_rq"):
        checked_shifts(arrays[name], name)
    dw = np.abs(arrays["depthwise_weight"].astype(np.int64)).reshape(depth, c, -1).sum(-1) * 128
    if dw.max() >= 1 << (COLOR_DW_ACC_BITS - 1):
        raise ValueError(f"a trunk depthwise sum can reach {dw.max()}")
    head = depth
    hdw = np.abs(arrays["head_depthwise_weight"].astype(np.int64)).reshape(c, 2, -1).sum(-1) * 128
    bounds = {
        "head depthwise": int(hdw.max()),
        "head contract": int(monarch_bound(arrays["contract_w1"][head], arrays["contract_w2"][head], CODE_MAX).max()),
    }  # fmt: skip
    for name, bound in bounds.items():
        if bound >= 1 << (ACC_BITS - 1):
            raise ValueError(f"the {name} sum can reach {bound}; its requant takes {ACC_BITS} bits")
    if np.any(arrays["residual_skip_mult"] != arrays["residual_mult"]):
        raise ValueError("residual_skip_mult must equal residual_mult (one multiplier)")
    if np.any((arrays["residual_skip_shift"] > 0) & (arrays["residual_main_shift"] > 0)):
        raise ValueError("at most one of residual_skip_shift and residual_main_shift is nonzero")
    if np.any(np.abs(arrays["residual_mult"].astype(np.int64)) >= 1 << (RESIDUAL_M_BITS - 1)):
        raise ValueError(f"residual_mult must fit {RESIDUAL_M_BITS} signed bits")
    if not np.array_equal(arrays["pool_support"][0], np.arange(len(arrays["head_neighbors"]))):
        raise ValueError("pool_support must be every head output, in order")


def render_package(
    arrays: dict[str, np.ndarray],
    layout: ColorLayout,
    latencies: dict[str, int],
    slr_layers: tuple[int, int, int],
    split: int | None = None,
    slr_layers_b: tuple[int, int, int] | None = None,
    head_slr: int | None = None,
    tail_opnd_reg: bool = False,
    head_binary_sel: bool = False,
) -> str:
    """The text of decoder_params_pkg.sv for a color export.

    `slr_layers` holds the first layer of SLR1, SLR2 and SLR3 of the whole
    decoder, or of part a with a `split`; `slr_layers_b` those of part b.
    `tail_opnd_reg` sets gru_cell OPND_REG and `head_binary_sel` the binary window
    select of color_head.
    """
    depth = arrays["depthwise_weight"].shape[0]
    c = layout.channels
    expanded = 2 * c
    gru_hidden = arrays["gru_weight_hh"].shape[1]
    dw_shifts = requant_shifts(arrays["depthwise_rq"]).astype(np.uint8)
    expand_adds = requant_adds(arrays["expand_bias"], arrays["expand_rq"]).astype(np.int64)
    # The serial trunk cores lack k M(1) (module docstring, "Cycles per site").
    k_e, k_c = serial_offsets(arrays, layout.ii)
    expand_adds[:depth] += k_e
    for i in range(depth):
        e = monarch_bound(arrays["expand_w1"][i], arrays["expand_w2"][i], CODE_MAX) + np.abs(k_e[i])
        if e.max() >= 1 << (ACC_BITS - 1) or np.abs(expand_adds[i]).max() >= 1 << ACC_BITS:
            raise ValueError(
                f"layer {i}: a serial expand sum or its requant add exceeds {ACC_BITS} bits"
            )
    expand_adds = expand_adds.astype(np.int32)
    residual_offset = folded_residual_offset(arrays, k_c)
    expand_shifts = requant_shifts(arrays["expand_rq"]).astype(np.uint8)
    pw = max(1, int(np.ceil(np.log2(max(layout.n, 2)))))
    uw = max(1, int(np.ceil(np.log2(max(len(layout.head_pos), 2)))))

    # Trunk depthwise kernel of (layer, channel): tap kt * 7 + j is bits [8 tap +: 8],
    # time tap kt = 0 the newest round (t + 1).
    kernels = arrays["depthwise_weight"][:, :, 0].reshape(depth * c, TIME_TAPS * TRUNK_TAPS)
    kernel_rows = [
        f"{TIME_TAPS * TRUNK_TAPS * 8}'h" + k[::-1].view(np.uint8).tobytes().hex() for k in kernels
    ]

    # Write ROM of position e: {bank, address}. Read ROM of position e: the
    # address of bank b at bits [baw b +: baw], the valid bit of bank b at bit
    # 7 baw + b, and the colour (the tile's own bank) above them.
    baw = max(1, int(np.ceil(np.log2(layout.bank_depth))))
    write_rows = [
        f"{3 + baw}'h{(int(layout.bank[e]) << baw) | int(layout.bank_addr[e]):x}"
        for e in range(layout.n)
    ]
    read_rows = []
    for e in range(layout.n):
        word = int(layout.bank[e]) << (BANKS * baw + BANKS)
        for b in range(BANKS):
            a = int(layout.read_addr[e, b])
            word |= (max(a, 0) << (baw * b)) | (int(a >= 0) << (BANKS * baw + b))
        read_rows.append(f"{BANKS * baw + BANKS + 3}'h{word:x}")
    bank_tap_rows = [f"{int(j)}" for j in layout.bank_tap]

    # Head tile at each position: {is head, index u}.
    slot = {int(p): u for u, p in enumerate(layout.head_pos)}
    head_slot_rows = [
        f"{uw + 1}'h{((1 << uw) | slot[e]) if e in slot else 0:x}" for e in range(layout.n)
    ]
    # Fire k: {sublattice, 3 x {valid, u}} of data qubit fire_order[k], tap k at bits [(uw+1) k +: uw+1].
    fire_rows = []
    for i in layout.fire_order:
        word = 0
        for k, u in enumerate(layout.head_neighbors[i]):
            word |= ((1 << uw) | int(u) if u >= 0 else 0) << ((uw + 1) * k)
        word |= int(layout.head_type[i]) << ((uw + 1) * HEAD_TAPS)
        fire_rows.append(f"{(uw + 1) * HEAD_TAPS + 1}'h{word:x}")
    # hc counts to the last fire, which may pass the round with a spill.
    cw = int(np.ceil(np.log2(max(layout.round_cycles, int(layout.fire_cycle[-1]) + 1) + 1)))
    fire_cycle_rows = [f"{cw}'d{int(v)}" for v in layout.fire_cycle]

    # The head depthwise weights: [sublattice][channel][tap], tap = 3 * time + k,
    # time 0 = round t + 1.
    constants = package.trunk_tables(
        arrays, depth, dw_shifts, expand_adds, expand_shifts, residual_offset
    )
    expand_lat = package.case_function(
        "color_expand_core_lat",
        "int",
        "layer",
        [latencies[f"monarch_e{l}"] for l in range(depth)],
        "0",
    )
    contract_lat = package.case_function(
        "color_contract_core_lat",
        "int",
        "layer",
        [latencies[f"monarch_c{l}"] for l in range(depth)],
        "0",
    )
    b_layers = slr_layers_b or (depth,) * 3
    if head_slr is None:
        head_slr = 3 if slr_layers[2] < depth else 2
    slr23_line = (
        "  // First trunk layer of SLR3 (PARAM_NUM_LAYERS: none).\n"
        f"  localparam int PARAM_SLR23_LAYER = {slr_layers[2]};\n"
    )
    return f"""{package.header("cascade.fpga.gen.color")}  localparam int PARAM_NUM_EMBEDDINGS = {TILE_CODES};
  localparam int PARAM_NUM_LAYERS = {depth};
  // First trunk layer of SLR1 and of SLR2 (PARAM_NUM_LAYERS: none in SLR2).
  // With a split, the SLRs of part a, and a boundary at the split means none.
  localparam int PARAM_SLR01_LAYER = {slr_layers[0]};
  localparam int PARAM_SLR12_LAYER = {slr_layers[1]};
{slr23_line}  // Two FPGAs (color_top LAYER_LO, LAYER_HI): part a holds layers 0 to
  // PARAM_SPLIT_LAYER - 1, part b the rest. PARAM_NUM_LAYERS: one FPGA.
  localparam int PARAM_SPLIT_LAYER = {depth if split is None else split};
  // First trunk layer of SLR1, SLR2 and SLR3 of part b (PARAM_NUM_LAYERS: none).
  localparam int PARAM_B_SLR01_LAYER = {b_layers[0]};
  localparam int PARAM_B_SLR12_LAYER = {b_layers[1]};
  localparam int PARAM_B_SLR23_LAYER = {b_layers[2]};
  // SLR of the head and the FP32 tail.
  localparam int PARAM_HEAD_SLR = {head_slr};
  localparam int PARAM_CHANNELS = {c};
  localparam int PARAM_CODE_DISTANCE = {int(arrays["code"][0])};
  // Channels and the width of one packed INT8 pixel.
  localparam int H = PARAM_CHANNELS;
  localparam int PIX_W = H * ACT_W;
  // Contract values of the surface options that color does not use.
  localparam int PARAM_EXTRA_COPIES = 0;
  localparam int PARAM_INTERLAYER_PIPE = 0;
  localparam int PARAM_TAIL_IH_FOLD = 0;
  localparam int PARAM_TAIL_DEQ_LANES = 0;
  localparam int PARAM_TAIL_RO_LANES = 0;
  localparam int PARAM_GRU_HIDDEN = {gru_hidden};
  // Phase P engines and phase H lanes of the FP32 tail (gru_cell P_ENGINES,
  // H_LANES).
  localparam int PARAM_TAIL_P_ENGINES = {layout.tail_engines};
  localparam int PARAM_TAIL_H_LANES = {layout.tail_lanes};
  // The W_ih rows run on the phase P engines (gru_cell IH_ON_P).
  localparam int PARAM_TAIL_IH_ON_P = {int(layout.tail_ih_on_p)};
  // The fast recurrence (gru_cell ELEM_FUSE and LUT_FAST).
  localparam int PARAM_TAIL_FAST_LOOP = {int(layout.tail_fast_loop)};
  // Operand registers before the phase P engines (gru_cell OPND_REG).
  localparam int PARAM_TAIL_OPND_REG = {int(tail_opnd_reg)};
  // Clock cycles per round: the frame, the layer reads, the head schedule,
  // and the FP32 tail all fit.
  localparam int PARAM_ROUND_CYCLES = {layout.round_cycles};

  // ---- Cycles per site ----------------------------------------------------------
  // The trunk takes one site every COLOR_II cycles. A frame-memory word and the
  // depthwise run in COLOR_II slices of COLOR_SLICE_CH channels; the trunk
  // Monarch cores take COLOR_LANE_BITS-bit lanes.
  localparam int COLOR_II = {layout.ii};
  localparam int COLOR_SLICE_CH = {c // layout.ii};
  localparam int COLOR_LANE_BITS = {8 // layout.ii};

  // ---- Color frame ------------------------------------------------------------
  // N tiles per frame, in the stream order of cascade.fpga.gen.color. Every trunk
  // neighbour of position e sits within COLOR_BANDWIDTH positions of e.
  localparam int COLOR_N = {layout.n};
  localparam int COLOR_POS_W = {pw};
  localparam int COLOR_BANDWIDTH = {layout.bandwidth};
  localparam int COLOR_DW_TAPS = {TRUNK_TAPS * TIME_TAPS};
  localparam int COLOR_DW_ACC_W = {COLOR_DW_ACC_BITS};
  // Frame banks (cascade.fpga.gen.color): COLOR_BANKS banks of up to 2^COLOR_BANK_AW words.
  localparam int COLOR_BANKS = {BANKS};
  localparam int COLOR_BANK_AW = {baw};

  // The expand requant between the Monarch cores takes MONARCH_REQUANT_LAT
  // cycles (monarch).
  localparam int MONARCH_REQUANT_LAT = {MONARCH_REQUANT_LAT};
  localparam int MONARCH_ACC_W = {ACC_BITS};
  // Latency of the expand and the contract core of each trunk layer.
{expand_lat}{contract_lat}
  // ---- Head ------------------------------------------------------------------
  // The head reads COLOR_HEAD_TILES tiles and writes COLOR_HEAD_W data qubits.
  // Each data qubit takes COLOR_HEAD_FOLD cycles of the folded depthwise, and the
  // data qubits fire at the cycles color_head_fire_cycle(k) after the first
  // position of a trunk frame arrives at the head.
  localparam int COLOR_HEAD_TILES = {len(layout.head_pos)};
  localparam int COLOR_HEAD_U_W = {uw};
  localparam int COLOR_HEAD_W = {layout.weight};
  localparam int COLOR_HEAD_CYCLE_W = {cw};
  localparam int COLOR_HEAD_FOLD = {layout.head_fold};
  // The fires of a round spill into the next round (color_head).
  localparam int COLOR_HEAD_SPILL = {int(layout.head_spill)};
  // 1: the window mux of a fire selects each tap's tile by its binary index.
  // 0: by one-hot selects, in groups of up to 7 tiles (color_head).
  localparam int PARAM_HEAD_BINARY_SEL = {int(head_binary_sel)};
  localparam int HEAD_DW_TAPS = {HEAD_TAPS * HEAD_TIME_TAPS};

  // Expand activation of every step: leaky, a negative code shifts right by
  // EXPAND_LEAK_SHIFT (floor).
  localparam int EXPAND_LEAK_SHIFT = {int(arrays["negative_slope_shift"][0])};
  // Latency of the head cores monarch_he (expand) and monarch_hc (contract).
  localparam int HEAD_EXPAND_LAT = {latencies["monarch_he"]};
  localparam int HEAD_CONTRACT_LAT = {latencies["monarch_hc"]};

{constants}
{package.dequant_scale(arrays["dequant_scale"])}
{package.surface_color_luts()}
{package.EMBEDDING_FUNCTION}
  // ---- Trunk ROMs ---------------------------------------------------------------
  // Depthwise kernel of (layer, channel): tap kt*7 + j is bits [8 tap +: 8].
{package.case_function("color_dw_kernel_row", f"logic [{TIME_TAPS * TRUNK_TAPS * 8 - 1}:0]", "row", kernel_rows)}
  function automatic logic [COLOR_DW_TAPS*8-1:0] color_dw_kernel(input int layer, input int channel);
    return color_dw_kernel_row(layer*PARAM_CHANNELS + channel);
  endfunction

{package.DW_SHIFT_FUNCTION}
  // The bank and the bank address of position e: {{bank, address}}.
{package.case_function("color_wbank", f"logic [{2 + baw}:0]", "e", write_rows)}
  // The reads of output position e: bank b reads address [COLOR_BANK_AW*b +:
  // COLOR_BANK_AW], its valid bit is bit 7*COLOR_BANK_AW + b, and the colour
  // of e (its own bank) sits in the top 3 bits. A bank without a tile reads zero.
{package.case_function("color_rd", f"logic [{BANKS * baw + BANKS + 2}:0]", "e", read_rows)}
  // The trunk tap that bank colour + o holds, o = 0 .. 6.
{package.case_function("color_bank_tap", "int", "o", bank_tap_rows)}
  // ---- Head ROMs ----------------------------------------------------------------
  // The head tile at position e: {{is head, index}}.
{package.case_function("color_head_slot", f"logic [{uw}:0]", "e", head_slot_rows)}
  // Fire k: the sublattice at bit 3*(COLOR_HEAD_U_W+1), and tap j of the data
  // qubit as {{valid, head tile index}} at bits [(COLOR_HEAD_U_W+1)*j +: COLOR_HEAD_U_W+1].
{package.case_function("color_head_fire", f"logic [{(uw + 1) * HEAD_TAPS}:0]", "k", fire_rows)}
  // Cycle of fire k, counted from the first position of the trunk frame.
{package.case_function("color_head_fire_cycle", f"logic [{cw - 1}:0]", "k", fire_cycle_rows)}
{package.shared_tail(expanded)}"""


class ColorDesign(Design):
    """The color decoder: a serial or II = 1 trunk over a tile stream, the head schedule, the FP32 tail."""

    generator = "cascade.fpga.gen.color"
    default_out = generated_dir("color")
    options = ("export", "gen_dir", "jobs", "slr_split", "split", "slr_split_b", "round_cycles")
    required = ("export",)

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--ii", type=int, default=4, choices=(1, 4), help="clock cycles per trunk site"
        )
        parser.add_argument(
            "--tail-engines",
            type=int,
            choices=TAIL_ENGINES,
            help="phase P engines of the tail (gru_cell P_ENGINES; default: the generator's choice)",
        )
        parser.add_argument(
            "--tail-lanes",
            type=int,
            choices=TAIL_LANES,
            help="phase H lanes of the tail (gru_cell H_LANES; default: the generator's choice)",
        )
        parser.add_argument(
            "--tail-ih-on-p",
            action="store_true",
            help="let the tail run W_ih on its 3 phase P engines (gru_cell IH_ON_P)",
        )
        parser.add_argument(
            "--tail-fast-loop",
            action="store_true",
            help="fuse elementwise multiply-adds and index the tables in fabric (gru_cell ELEM_FUSE, LUT_FAST)",
        )
        parser.add_argument(
            "--tail-opnd-reg",
            action="store_true",
            help="register the operands of the tail's phase P engines (gru_cell OPND_REG)",
        )
        parser.add_argument(
            "--head-fold",
            type=int,
            help="cycles per data qubit of the head (default: the largest divisor of C in 2 to 8 that fits the round)",
        )
        parser.add_argument(
            "--head-binary-sel",
            action="store_true",
            help="select the head window tiles by binary index, not one-hot (color_head)",
        )

    def load(self) -> None:
        with np.load(self.args.export, allow_pickle=False) as archive:
            arrays = {k: archive[k] for k in archive.files}
        # At d = 3 every head target has type 0, and the export keeps one head
        # weight set. The RTL holds two; the second set is zero and never fires.
        # Only the package gets the padded set.
        hdw = arrays["head_depthwise_weight"]
        if hdw.shape[1] == 1 and not arrays["head_target_type"].any():
            arrays["head_depthwise_weight"] = np.concatenate([hdw, np.zeros_like(hdw)], axis=1)
        validate(arrays)
        self.arrays = arrays

    def layout(self) -> None:
        args = self.args
        self.plan = ColorLayout(
            self.arrays, args.round_cycles, args.ii, args.tail_ih_on_p,
            args.tail_fast_loop, args.head_fold,
            args.tail_engines, args.tail_lanes,
        )  # fmt: skip
        self.depth = self.arrays["depthwise_weight"].shape[0]
        if args.split is None:
            if args.slr_split_b:
                self.parser.error("--slr-split-b needs --split")
            self.slr_layers = slr_boundaries(self.depth, args.slr_split)
            self.slr_layers_b = self.head_slr = None
        else:
            self.slr_layers, self.slr_layers_b, self.head_slr = split_boundaries(
                self.depth,
                args.split,
                args.slr_split,
                args.slr_split_b,
                head_alone_third_only=False,
            )

    def write_data(self, staging: Path) -> None:
        # The co-simulation's reference reads the export as it is.
        shutil.copy(self.args.export, staging / "params.npz")
        self.plan.save(staging / "stream_order.npz")
        # The co-simulation adds k M(1) back to the contract accumulators that it probes.
        k_e, k_c = serial_offsets(self.arrays, self.args.ii)
        np.savez(staging / "serial_offsets.npz", expand=k_e, contract=k_c)

    def core_specs(self) -> list[cores.CoreSpec]:
        arrays, depth, c = self.arrays, self.depth, self.plan.channels
        steps = [(f"monarch_e{layer}", f"monarch_c{layer}", layer) for layer in range(depth)]
        steps.append(("monarch_he", "monarch_hc", depth))
        specs = []
        for expand, contract, step in steps:
            # The trunk cores take serial slices; the head cores take INT8 lanes.
            bits = 8 if step == depth else 8 // self.args.ii
            specs.append(
                cores.CoreSpec(
                    expand,
                    arrays["expand_w1"][step],
                    arrays["expand_w2"][step],
                    c,
                    2 * c,
                    bits,
                )
            )
            specs.append(cores.CoreSpec(contract, arrays["contract_w1"][step], arrays["contract_w2"][step], 2 * c, c, bits))  # fmt: skip
        return specs

    def select_shape(self) -> tuple[int, int, int, int]:
        c = self.plan.channels
        return self.depth, c, 2 * c, 8 // self.args.ii

    def package_section(self, latencies: dict[str, int]) -> str:
        return render_package(
            self.arrays, self.plan, latencies, self.slr_layers, self.args.split,
            self.slr_layers_b, self.head_slr, self.args.tail_opnd_reg, self.args.head_binary_sel,
        )  # fmt: skip

    def floorplan_options(self) -> dict:
        return {"design": "color"}

    def record(self) -> dict:
        args, layout = self.args, self.plan
        return {
            "slr_split": list(args.slr_split) if args.slr_split else None,
            "split": args.split,
            "slr_split_b": list(args.slr_split_b) if args.slr_split_b else None,
            "ii": args.ii,
            "round_cycles": layout.round_cycles,
            "bandwidth": layout.bandwidth,
            "head_fold": layout.head_fold,
            "tail_engines": layout.tail_engines,
            "tail_lanes": layout.tail_lanes,
            "tail_ih_on_p": layout.tail_ih_on_p,
            "tail_fast_loop": layout.tail_fast_loop,
            "tail_opnd_reg": args.tail_opnd_reg,
            "head_spill": layout.head_spill,
            "head_binary_sel": args.head_binary_sel,
            "tail_dspfp": layout.tail_dspfp,
        }

    def summary(self, out: Path) -> str:
        layout = self.plan
        return (
            f"wrote {out}: N={layout.n}, bandwidth {layout.bandwidth}, head fold {layout.head_fold}, "
            f"tail engines {layout.tail_engines}, tail lanes {layout.tail_lanes} "
            f"({layout.tail_dspfp} DSPFP32), round {layout.round_cycles} cycles"
        )


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    generate(ColorDesign(), argv, prog)


if __name__ == "__main__":
    main()
