import math

import numpy as np
import torch

from cascade.model.quant.qat import (
    SIG_STEP,
    SIG_TABLE,
    ActQuant,
    exp_f32,
    lut_sigmoid,
    pow2_snap,
    quant_monarch,
)


def test_leaky_quant_is_an_arithmetic_shift_of_the_rounded_code():
    """Leaky codes: round half to even, clamp to [-1024, 127], then floor-shift negatives by 3."""
    g = torch.Generator().manual_seed(0)
    x = torch.cat([torch.randn(4096, generator=g) * 40, torch.arange(-40, 40) + 0.5])
    q = ActQuant(leaky=True)
    with torch.no_grad():
        q.log_scale.fill_(math.log(0.25))
    s = q.scale.detach()
    assert s.item() == 0.25  # a power of two: x * s / s is exact
    codes = (q(x * s).detach() / s).numpy()
    r = np.clip(np.rint(x.numpy()), -1024, 127).astype(np.int64)
    expected = np.where(r < 0, r >> 3, r)
    np.testing.assert_array_equal(codes, expected)


def test_quant_gradient_is_straight_through_with_leaky_slope():
    """The gradient is 1 for x >= 0 and 1/8 for x < 0 inside the clamp, and 0 outside it."""
    q = ActQuant(leaky=True)
    x = torch.tensor([3.0, -3.0, 500.0, -2000.0], requires_grad=True)
    q(x).sum().backward()
    assert x.grad.tolist() == [1.0, 0.125, 0.0, 0.0]


def test_pow2_snap_is_the_smallest_power_of_two_multiplier():
    g = torch.Generator().manual_seed(0)
    scale = torch.rand(512, generator=g, dtype=torch.float64) * 5 + 1e-3
    factor = torch.rand(512, generator=g, dtype=torch.float64) * 3 + 1e-3
    # Products that are already powers of two stay put.
    scale[:3], factor[:3] = torch.tensor([0.5, 3.0, 0.375]), torch.tensor([1.0, 4 / 3, 1 / 3])
    snapped = pow2_snap(scale, factor)
    y = (snapped * factor).numpy()
    k = np.round(np.log2(y))
    np.testing.assert_allclose(y, 2.0**k, rtol=1e-15)  # fp64: one rounding of the division
    assert (snapped >= scale * (1 - 1e-15)).all()
    assert (2.0 ** (k - 1) < (scale * factor).numpy()).all()
    assert torch.equal(snapped[:1], scale[:1])


def test_exp_f32_is_correctly_rounded():
    """exp_f32(x) is the float32 nearest to exp(x): within half an ulp of the fp64 value."""
    for x in np.linspace(-20, 20, 401):
        v = np.float32(exp_f32(float(x)))
        ulp = np.spacing(v)
        assert abs(float(v) - math.exp(x)) <= 0.5 * float(ulp)


def test_monarch_quant_grid():
    """w1 rows are integers times absmax/7; w2 rows (with w1's row scales folded in) are integers
    times a scale whose product with the factor is a power of two."""
    g = torch.Generator().manual_seed(2)
    w1, w2 = torch.randn(4, 8, 4, generator=g), torch.randn(4, 8, 8, generator=g)
    factor = torch.tensor(0.3)
    q1, q2 = quant_monarch(w1, w2, factor)
    s1 = w1.abs().amax(-1, keepdim=True) / 7
    c1 = q1 / s1
    torch.testing.assert_close(c1, c1.round(), rtol=0, atol=1e-5)
    assert (c1.round().abs().amax(-1) == 7).all()
    # Row r of w1 block b feeds column r of the shuffled w2 blocks.
    col = s1[..., 0].T.reshape(4, -1)[:, None, :]
    v = (q2 * col).double()
    # The row scale is the smallest s >= absmax / 7 with s * factor a power of two.
    f = factor.double()
    scale = (
        2.0 ** torch.ceil(torch.log2(w2.double().mul(col).abs().amax(-1, keepdim=True) / 7 * f)) / f
    )
    c2 = v / scale
    torch.testing.assert_close(c2, c2.round(), rtol=0, atol=1e-5)
    assert (c2.round().abs() <= 7).all()
    torch.testing.assert_close(c2, (w2 * col).double() / scale, rtol=0, atol=0.5 + 1e-6)


def test_lut_sigmoid_reads_the_table_with_half_even_rounding():
    """Inputs round to the 1/64 grid (ties to even) and saturate at the table ends."""
    k = torch.tensor([-600, -512, -3, 0, 5, 511, 700])
    x = torch.cat([k / SIG_STEP, torch.tensor([2.5, 3.5, -2.5]) / SIG_STEP])
    idx = torch.cat([k.clamp(-512, 511), torch.tensor([2, 4, -2])]) + 512
    assert torch.equal(lut_sigmoid(x, SIG_TABLE), SIG_TABLE[idx])
    torch.testing.assert_close(
        SIG_TABLE[idx], torch.sigmoid(x.clamp(-8, 511 / 64)), atol=4e-3, rtol=0
    )
