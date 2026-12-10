"""Triton kernel for the gradient of a table lookup: the sum of the gradient rows of each index.

`table_grad(idx, g, rows)` returns g_table[k] = sum of g[i] over the i with idx[i] = k, as
hot^T @ g with the one-hot codes hot computes it. The kernel reads g once. Each program walks
blocks of RB rows and BC channels and adds hot^T @ g of each block on the tensor cores. The
product runs as three TF32 products (`input_precision="tf32x3"`): hot is exact in TF32, and
g splits into a hi and a lo TF32 part, so each sum matches fp32 to about 2^-21.

A bf16 g takes one bf16 product per block: hot and g are exact in bf16, and the sums run in
fp32.
"""

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

# Rows per block, channels per program, programs along the rows, warps, and pipeline stages of the row
# loop.
RB, BC, PROGRAMS, WARPS, STAGES = 64, 64, 216, 4, 3
# Table rows, padded to the 16 rows of an mma tile.
KP = 16


@triton.jit
def _table_grad(idx_ptr, g_ptr, part_ptr, M, C: tl.constexpr, RB: tl.constexpr, BC: tl.constexpr,
                KP: tl.constexpr, BF16: tl.constexpr, STAGES: tl.constexpr):  # fmt: skip
    """part[pid, k] = the sum of g over this program's rows with idx = k."""
    pid = tl.program_id(0)
    npr = tl.num_programs(0)
    r = tl.arange(0, RB)
    k = tl.arange(0, KP)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    cm = c < C
    acc = tl.zeros((KP, BC), tl.float32)
    for r0 in tl.range(pid * RB, M, npr * RB, num_stages=STAGES):
        rows = r0 + r
        rm = rows < M
        idx = tl.load(idx_ptr + rows, mask=rm, other=-1)
        g = tl.load(
            g_ptr + rows.to(tl.int64)[:, None] * C + c[None, :],
            mask=rm[:, None] & cm[None, :],
            other=0.0,
        )
        if BF16:
            acc = tl.dot((k[:, None] == idx[None, :]).to(tl.bfloat16), g, acc)
        else:
            hot = (k[:, None] == idx[None, :]).to(tl.float32)
            acc = tl.dot(hot, g, acc, input_precision="tf32x3")
    tl.store(part_ptr + (pid * KP + k)[:, None] * C + c[None, :], acc, mask=cm[None, :])


@triton_op("cascade::table_grad", mutates_args={})
def table_grad(idx: torch.Tensor, g: torch.Tensor, rows: int) -> torch.Tensor:
    """(rows, C) fp32: the sum of the rows of g (..., C) fp32 or bf16 of each index in idx (...), rows <= 16."""
    assert rows <= KP
    c = g.shape[-1]
    m = idx.numel()
    nprog = min(PROGRAMS, triton.cdiv(m, RB))
    part = torch.empty((nprog, KP, c), device=g.device, dtype=torch.float32)
    wrap_triton(_table_grad)[(nprog, triton.cdiv(c, BC))](
        idx.contiguous(),
        g.contiguous(),
        part,
        m,
        C=c,
        RB=RB,
        BC=BC,
        KP=KP,
        BF16=g.dtype == torch.bfloat16,
        STAGES=STAGES,
        num_warps=WARPS,
    )
    return part[:, :rows].sum(0)
