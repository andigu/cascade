"""SLR boundaries of the trunk blocks of one FPGA, and of a decoder split over two FPGAs.

A block is a trunk layer (surface, color) or a half-step (BB). A boundary is the first block of
SLR1, SLR2 or SLR3; the end of the blocks of a part means no block there.
"""

from __future__ import annotations


def _starts(first: int, counts: tuple[int, ...], end: int) -> tuple[int, int, int]:
    """First block of SLR1, SLR2 and SLR3 when `counts` blocks from `first` fill SLR0, SLR1, ...

    `end` means no block there.
    """
    starts = [first + sum(counts[:i]) for i in range(1, len(counts))] + [end] * (4 - len(counts))
    return starts[0], starts[1], starts[2]


def slr_boundaries(depth: int, slr_split: tuple[int, ...] | None) -> tuple[int, int, int]:
    """First block of SLR1, SLR2 and SLR3 of `depth` blocks; `depth` means no block there.

    `slr_split` gives 2 to 4 positive counts summing to `depth`; the default puts the larger half
    in SLR0 and the rest in SLR1.
    """
    if slr_split is None:
        return (depth + 1) // 2, depth, depth
    if len(slr_split) not in (2, 3, 4) or sum(slr_split) != depth or min(slr_split) < 1:
        raise ValueError(f"slr_split {slr_split} must be 2 to 4 positive counts summing to {depth}")
    return _starts(0, slr_split, depth)


def split_boundaries(
    depth: int,
    split: int,
    slr_a: tuple[int, ...] | None,
    slr_b: tuple[int, ...] | None,
    head_alone_third_only: bool = True,
) -> tuple[tuple[int, int, int], tuple[int, int, int], int]:
    """SLR boundaries of a two-FPGA build: part a's, part b's, and the head's SLR.

    Part a holds blocks 0 to split - 1, part b the rest. The default of each part puts its larger
    half in SLR0. Part b's counts (1 to 4) sum to depth - split, and all but the last are
    positive. A last count of 0 puts the head and the tail alone in that SLR; otherwise they sit
    in the SLR of the last block.

    - `head_alone_third_only` (surface): part a takes 1 to 4 positive counts summing to `split`,
      and the 0 may only be the third count: the head then sits alone in SLR2 behind the
      SLR1 -> SLR2 crossing, as in a whole decoder with two counts (decoder_top g_slr12).
    - Otherwise (color): part a takes the counts of `slr_boundaries`, and any last count of a
      list of 2 to 4 may be 0.
    """
    if not 0 < split < depth:
        raise ValueError(f"split {split} must be between 1 and {depth - 1}")
    if head_alone_third_only:
        if slr_a is None:
            slr_a = ((split + 1) // 2, split // 2) if split > 1 else (1,)
        if not 1 <= len(slr_a) <= 4 or sum(slr_a) != split or min(slr_a) < 1:
            raise ValueError(f"slr_split {slr_a} must be 1 to 4 positive counts summing to {split}")
        a = _starts(0, slr_a, split)
    else:
        a = slr_boundaries(split, slr_a)
    n_b = depth - split
    if slr_b is None:
        slr_b = ((n_b + 1) // 2, n_b // 2) if n_b > 1 else (1,)
    zero_ok = len(slr_b) == 3 if head_alone_third_only else len(slr_b) >= 2
    if (
        not 1 <= len(slr_b) <= 4 or sum(slr_b) != n_b or min(slr_b[:-1], default=1) < 1
        or slr_b[-1] < 0 or (slr_b[-1] == 0 and not zero_ok)
    ):  # fmt: skip
        only = "only a third, last count" if head_alone_third_only else "only the last"
        raise ValueError(
            f"slr_split_b {slr_b} must be 1 to 4 counts summing to {n_b}; {only} may be 0"
        )
    # A trailing 0 adds an SLR for the head alone; its boundary is the end.
    return a, _starts(split, slr_b, depth), len(slr_b) - 1
