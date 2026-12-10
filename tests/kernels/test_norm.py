"""The Triton BatchNorm ops `norm.bn_act` and `norm.residual_bn` agree with BatchNorm1d.

The oracle is BatchNorm1d in fp64 on the values the kernels see. Each output and gradient of a
kernel must be as close to the oracle as the PyTorch path in the input dtype is: the error may
exceed the PyTorch error by at most one unit roundoff of the output dtype times the largest
oracle value. A wrong mean, variance, gradient term or running-statistics update gives errors of
the size of the values themselves.

The gradients of the affine and of gamma are sums over all rows. The kernels sum them in another
order than PyTorch, so their error may also exceed the PyTorch error by the fp32 rounding bound
of their own sum: n 2^-24 times the sum of the absolute terms, with n the adds of the longest
chain (`reduction_depth`). The input gradient dx = (gz - xhat proj - mean(gz)) invstd weight reads
two of these sums, proj = mean(gz xhat) and mean(gz), so its error may exceed the PyTorch error
by their bounds times |xhat| and invstd |weight|.
"""

import math

import pytest
import torch
import torch.nn.functional as F
import triton
from helpers import UNIT_ROUNDOFF

from cascade.model.kernels.norm import batchnorm
from cascade.model.kernels.runtime import num_sms

ROWS = 100_003  # not a multiple of any tile
# The roundings that form one summed term: the SiLU gradient or the input-gradient formula.
TERM_ROUNDINGS = 8
SILU_GRAD_MAX = 1.1  # max |d silu(z) / dz|, about 1.0998


def reduction_depth(channels: int) -> int:
    """The fp32 adds on the longest chain of a kernel sum over ROWS rows, plus TERM_ROUNDINGS.

    Each program adds its tiles in sequence, then sums the rows of its tile as a tree. The
    partials combine in fp64.
    """
    rows_per_tile = batchnorm.TILE // triton.next_power_of_2(channels)
    tiles = math.ceil(ROWS / rows_per_tile)
    programs = min(tiles, batchnorm.PROGRAMS_PER_SM * num_sms())
    return math.ceil(tiles / programs) + int(math.log2(rows_per_tile)) + TERM_ROUNDINGS


def run(norm, residual: bool, silu: bool, x, m, gamma, g, kernel: bool, out_dtype=None):
    """(out, grads of the tensor inputs and the affine) of one training-mode step.

    Without residual, the op is norm with or without the SiLU. out_dtype rounds the output of
    the residual op, as the bf16 residual stream does.
    """
    ins = [x.clone().requires_grad_()]
    if residual:
        ins += [m.clone().requires_grad_(), gamma.clone().requires_grad_()]
    if kernel and residual:
        out = batchnorm.residual_bn(*ins, norm, out_dtype)
    elif kernel:
        out = batchnorm.bn_act(ins[0], norm, silu=silu)
    elif residual:
        out = norm(ins[0] + ins[2] * ins[1])
        out = out if out_dtype is None else out.to(out_dtype)
    else:
        out = F.silu(norm(ins[0])) if silu else norm(ins[0])
    grads = torch.autograd.grad(out, [*ins, norm.weight, norm.bias], g.to(out.dtype))
    return [out, *grads]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "residual, silu, channels, out_dtype",
    [
        (False, True, 64, None),
        (False, False, 64, None),
        (True, False, 256, None),
        (True, False, 256, torch.bfloat16),
        (True, False, 48, None),
    ],
)
def test_batchnorm_ops_match_batchnorm1d(residual, silu, channels, out_dtype, dtype):
    """Outputs, gradients and running statistics of the ops match the fp64 BatchNorm1d as
    closely as the PyTorch path does. bn_act runs with and without the SiLU (the post-norm of
    the inverted step); 48 channels pads the tile lanes; a bf16 out_dtype rounds the residual
    output as the bf16 stream does."""
    torch.manual_seed(0)  # the affine and running statistics of the template
    gen = torch.Generator(device="cuda").manual_seed(0)
    template = torch.nn.BatchNorm1d(channels)
    with torch.no_grad():
        template.weight.uniform_(0.5, 1.5)
        template.bias.uniform_(-0.3, 0.3)
        template.running_var.uniform_(0.5, 2.0)
    x = torch.randn(ROWS, channels, device="cuda", generator=gen) * 2 + 3
    x = x if residual else x.to(dtype)
    m = torch.randn(ROWS, channels, device="cuda", generator=gen).to(dtype)
    gamma = torch.rand(channels, device="cuda", generator=gen) + 0.5
    g = torch.randn(ROWS, channels, device="cuda", generator=gen)
    if out_dtype is not None:
        # The ops take the output gradient in the output dtype. Round it here, so the fp64
        # oracle sees the same values: an unrounded oracle gradient differs by 2^-9 per row,
        # which over ROWS rows moves the gamma gradient by about sqrt(ROWS) 2^-9 for every path.
        g = g.to(out_dtype).float()

    def step(kernel: bool, double: bool):
        norm = torch.nn.BatchNorm1d(channels).cuda()
        norm.load_state_dict(template.state_dict())
        if double:
            norm.double()
            args = [t.double() for t in (x, m, gamma, g)]
            return run(norm, residual, silu, *args, kernel=kernel), norm
        return run(norm, residual, silu, x, m, gamma, g, kernel=kernel, out_dtype=out_dtype), norm

    want, ref_norm = step(kernel=False, double=True)
    torch_path, torch_norm = step(kernel=False, double=False)
    got, norm = step(kernel=True, double=False)
    names = ["out", "dx", *(["dm", "dgamma"] if residual else []), "dweight", "dbias"]
    # The absolute terms of each sum over the rows, from the oracle's values.
    v = (x.double() + gamma.double() * m.double()) if residual else x.double()
    xhat = (v - v.mean(0)) / torch.sqrt(v.var(0, unbiased=False) + template.eps)
    gz = g.double().abs() * (SILU_GRAD_MAX if silu else 1.0)
    abs_sums = {"dweight": (gz * xhat.abs()).sum(0), "dbias": gz.sum(0)}
    if residual:
        abs_sums["dgamma"] = (m.double().abs() * want[1].abs()).sum(0)
    depth = reduction_depth(channels)
    # The bound of dx from the sums that it reads, per channel.
    invstd = 1 / torch.sqrt(v.var(0, unbiased=False) + template.eps)
    coef = (xhat.abs().max(0).values * abs_sums["dweight"] + abs_sums["dbias"]) / ROWS
    dx_slack = (
        depth * UNIT_ROUNDOFF[torch.float32] * coef * invstd * template.weight.double().cuda().abs()
    )
    abs_dx = {"dx": dx_slack.max().item()}
    if residual:
        abs_dx["dm"] = (dx_slack * gamma.double()).max().item()
    for name, a, t, r in zip(names, got, torch_path, want):
        assert a.dtype == t.dtype, name
        slack = UNIT_ROUNDOFF[a.dtype] * r.abs().max().item()
        if name in abs_sums:
            slack += depth * UNIT_ROUNDOFF[torch.float32] * abs_sums[name].max().item()
        slack += abs_dx.get(name, 0.0)
        err = (a.double() - r).abs().max().item()
        err_torch = (t.double() - r).abs().max().item()
        assert err <= err_torch + slack, f"{name}: error {err:.3g}, PyTorch {err_torch:.3g}"
    for name in ("running_mean", "running_var"):
        r = getattr(ref_norm, name)
        err = (getattr(norm, name).double() - r).abs().max().item()
        err_torch = (getattr(torch_norm, name).double() - r).abs().max().item()
        assert err <= err_torch + UNIT_ROUNDOFF[torch.float32] * r.abs().max().item(), name
    assert norm.num_batches_tracked.item() == 1
