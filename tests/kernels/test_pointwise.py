"""The pointwise kernels (`kernels.pointwise`) agree with their fp64 oracles.

`bn_mlp` agrees with the pointwise maps of the inverted step. The oracle is the PyTorch
composition in fp64 on the values the kernel sees: BatchNorm1d, the expand map and bias, SiLU,
the contract map, gamma and the skip. For each output and gradient, the kernel's error relative
to the largest oracle value may be at most twice that of the PyTorch path under bf16 autocast,
plus one bf16 unit roundoff. A wrong term gives errors of the size of the values themselves.

The row backward kernels (`row_bwd`, `row_bwd_wide`) of the rapids training step match an fp64
oracle with the kernels' roundings, at row counts M that leave most rows of the last step past M.
That oracle computes the row part of a step in fp64: z, z @ De, e and m round to bf16 as
values; the gradients of m and of z @ De round to bf16, as the kernels round the inputs of the
next product. Autograd forms the gradients: rounding passes them straight through, a clamp
passes them inside its range, and the leaky quantizer has slope 1/8 below zero. The rows past M
of the last step must give no gradient. The test fills the memory past M and the memory of the
outputs with NaN, so a kernel that reads past M or leaves an output unwritten fails.
"""

import copy

import pytest
import torch
import torch.nn.functional as F
from helpers import UNIT_ROUNDOFF

from cascade.model.kernels import pointwise
from cascade.model.kernels.pointwise import mlp, row_bwd_wide, row_fwd

ROWS = 50_003  # not a multiple of the tile


def run(norm, x, params, skip, kernel: bool, g):
    """(y, grads of x, skip, the params and the affine of `norm`) of one training-mode step."""
    x = x.clone().requires_grad_()
    w1, b1, w2, gamma = (p.clone().requires_grad_() for p in params)
    skip = None if skip is None else skip.clone().requires_grad_()
    if kernel:
        y = mlp.bn_mlp(x, norm, w1, b1, w2, gamma if skip is not None else None, skip)
    else:
        with torch.autocast("cuda", torch.bfloat16, enabled=x.dtype == torch.bfloat16):
            z = norm(x.reshape(-1, x.shape[-1])).view_as(x)
            if x.dtype != torch.float64:
                z = z.to(x.dtype)
            e = F.silu(F.linear(z, w1) + b1)
            y = F.linear(e, w2 * gamma[:, None] if skip is not None else w2)
        y = y.to(torch.promote_types(x.dtype, torch.float32))
        if skip is not None:
            y = skip + y
    ins = [x, *([] if skip is None else [skip, gamma]), w1, b1, w2, norm.weight, norm.bias]
    return [y, *torch.autograd.grad(y, ins, g.to(y.dtype))]


@pytest.mark.parametrize("residual", [False, True])
# (16, 48): a hidden width that the forward's chunks of 32 do not divide.
@pytest.mark.parametrize("channels, hidden", [(64, 128), (32, 128), (64, 64), (16, 48)])
def test_bn_mlp_matches_pytorch(channels, hidden, residual):
    """Outputs, gradients and running statistics match the fp64 oracle as closely as the
    PyTorch path under bf16 autocast does."""
    dtype = torch.bfloat16
    gen = torch.Generator(device="cuda").manual_seed(0)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, generator=gen, device="cuda") * scale

    x = (randn(ROWS, channels) * 2 + 0.5).to(dtype)
    skip = randn(ROWS, channels).to(dtype) if residual else None
    params = [
        randn(hidden, channels, scale=channels**-0.5),
        randn(hidden, scale=0.3),
        randn(channels, hidden, scale=hidden**-0.5),
        randn(channels, scale=0.5),
    ]
    g = randn(ROWS, channels)
    template = torch.nn.BatchNorm1d(channels).cuda()
    with torch.no_grad():
        template.weight.uniform_(0.5, 1.5, generator=gen)
        template.bias.uniform_(-0.3, 0.3, generator=gen)
    norms = {k: copy.deepcopy(template) for k in ("oracle", "torch", "kernel")}
    norms["oracle"].double()
    oracle = run(
        norms["oracle"],
        x.double(),
        [p.double() for p in params],
        None if skip is None else skip.double(),
        False,
        g.double(),
    )
    ref = run(norms["torch"], x, params, skip, False, g)
    out = run(norms["kernel"], x, params, skip, True, g)
    u = UNIT_ROUNDOFF[dtype]
    names = ["y", "dx", *(["dskip", "dgamma"] if residual else []), "dw1", "db1", "dw2"]
    names += ["dnorm_w", "dnorm_b"]
    for name, o, r, k in zip(names, oracle, ref, out, strict=True):
        scale = o.abs().max().item()
        err_ref = (r.double() - o).abs().max().item() / scale
        err = (k.double() - o).abs().max().item() / scale
        assert err <= 2 * err_ref + u, f"{name}: kernel {err:.3g}, PyTorch {err_ref:.3g}"
    for stat in ("running_mean", "running_var"):
        o = getattr(norms["oracle"], stat)
        k = getattr(norms["kernel"], stat)
        assert (k.double() - o).abs().max() <= 1e-5 * o.abs().max(), stat


# ---------------------------------------------------------------------------
# Row backward of the rapids training step

# (C, kernel width): every row width of the rapids recipes, and C = 24 on rows of 32
# (`fused.PAD`).
LAYOUTS = [(16, 16), (24, 32), (32, 32), (40, 40), (48, 48), (64, 64), (72, 72), (128, 128)]


def step_rows(cv: int) -> int:
    """Rows per step of the backward kernel of width cv."""
    if cv == 32:
        return 64
    e = 2 * cv // (2 if (cv, 2 * cv) in row_bwd_wide.SPLIT else 1)
    return 16 * row_bwd_wide.NW[cv] // (e // row_bwd_wide.EP[cv])


def rb(t):
    """t rounded to bf16 as a value; the gradient passes unchanged."""
    return t + (t.to(torch.bfloat16).to(t.dtype) - t).detach()


class _RoundGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t):
        return t.clone()

    @staticmethod
    def backward(ctx, g):
        return g.to(torch.bfloat16).to(g.dtype)


def rg(t):
    """t, with its gradient rounded to bf16."""
    return _RoundGrad.apply(t)


def ste(t):
    """Round half to even, with the straight-through gradient."""
    return t + (torch.round(t) - t).detach()


def setup(c, cv, m_rows, post, seed=0):
    """Inputs of width cv with the channels past c zero, as `fused` pads them."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, device="cuda", generator=g)
    e, ev = 2 * c, 2 * cv
    pad = lambda t, *n: torch.nn.functional.pad(t, [p for k in reversed(n) for p in (0, k)])
    dw = pad(rnd(m_rows, c), cv - c).bfloat16()
    codes = pad(torch.randint(-128, 128, (m_rows, c), device="cuda", generator=g), cv - c)
    gain, shift, be = 1 + 0.3 * rnd(c), 0.2 * rnd(c), 0.5 * rnd(e)
    vec = [pad(gain, cv - c), pad(shift, cv - c), pad(be, ev - e)]
    if post:
        # (k, h, gain2, alpha2, beta2) of the post-norm: out = round(y k + h) mostly in range.
        post_vec = (20 + rnd(c), rnd(c), 1 + 0.2 * rnd(c), 0.5 * rnd(c), 0.5 * rnd(c))
        vec += [pad(t, cv - c) for t in post_vec]
    vec = torch.cat(vec).float()
    scal = torch.tensor([0.05, 0.03, 0.02, 0.02], device="cuda")
    de = pad(rnd(c, e) / c**0.5, cv - c, ev - e).bfloat16()
    dc = pad(rnd(e, c) / e**0.5, ev - e, cv - c).bfloat16()
    gy = pad(rnd(m_rows, c), cv - c)
    return dw, codes.to(torch.int8), vec, scal, de, dc, gy


def oracle(dw, codes, vec, scal, de, dc, gy, post):
    """(leaves with their gradients, the skip gradient or None, m) in fp64."""
    cv, ev = de.shape
    f64 = lambda t: t.double().requires_grad_()
    x, gain, shift, be = f64(dw), f64(vec[:cv]), f64(vec[cv : 2 * cv]), f64(vec[2 * cv :][:ev])
    s1, s2, s_in, s_out = (f64(s) for s in scal)
    w_de, w_dc = f64(de), f64(dc)
    z = rb(ste(x * gain / s1).clamp(-128, 127) * s1 + shift)
    pre = rg(rb(z @ w_de)) + be
    r = ste(pre / s2).clamp(max=127)
    neg = pre < 0
    leaky = torch.where(neg, r / 8 + (torch.floor(r / 8) - r / 8).detach(), r)
    act = rb(torch.where(neg & (r < -1024), torch.full_like(r, -128.0), leaky) * s2)
    m = rg(rb(act @ w_dc))
    leaves = (x, gain, shift, be, s1, s2, s_out, w_de, w_dc)
    if not post:
        out = ste(m / s_out).clamp(-128, 127)
        (out * s_out * gy.double()).sum().backward()
        return leaves, None, m.detach()
    k, h, gain2, alpha2, beta2 = vec[2 * cv + ev :].double().view(5, cv)
    y = codes.double() * s_in + m
    rp = torch.round(y.detach() * k + h)
    gz = torch.where((rp >= -128) & (rp <= 127), gy.double(), 0.0)
    g_y = gz * gain2 + alpha2 + beta2 * y.detach()
    (y * g_y).sum().backward()
    return leaves, g_y, m.detach()


def nan_tail(t, rows):
    """t as the first rows of a buffer whose rows past t hold NaN (127 for integers)."""
    buf = torch.full((t.shape[0] + rows, *t.shape[1:]), 127 if t.dtype == torch.int8 else torch.nan,
                     device=t.device, dtype=t.dtype)  # fmt: skip
    buf[: t.shape[0]] = t
    return buf[: t.shape[0]]


def rel(a, b) -> float:
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp(min=1e-30)).item()


@pytest.mark.parametrize("post", [False, True], ids=["plain", "post"])
@pytest.mark.parametrize("c, cv", LAYOUTS, ids=[f"C{c}" for c, _ in LAYOUTS])
def test_row_backward_matches_oracle_with_a_partial_last_step(c, cv, post):
    rows = step_rows(cv)
    # The padding rows are most of a step, so their sums would be a large share of a gradient.
    m_rows = 8 * rows + 3
    dw, codes, vec, scal, de, dc, gy = setup(c, cv, m_rows, post)
    leaves, g_y, m_ref = oracle(dw, codes, vec, scal, de, dc, gy, post)
    dw, codes, gy = (nan_tail(t, rows) for t in (dw, codes, gy))
    ev = 2 * cv
    fwd_vec = vec[: 2 * cv + ev]
    if post:
        m, _ = row_fwd.row_post(dw, codes, fwd_vec, scal, de, dc)
    else:
        m = row_fwd.row_forward(dw, fwd_vec, scal, de, dc, False)[2]
    m = nan_tail(m, rows) if m.numel() else m

    def backward():
        return pointwise.row_backward(dw, codes, gy, vec, scal, de, dc, post, m)

    # The outputs take the memory of NaN tensors of their sizes, so an unwritten value shows.
    shapes = [(t.shape, t.dtype) for t in backward()]
    poison = [torch.full(s, torch.nan, device="cuda", dtype=d) for s, d in shapes]
    del poison
    g_dw, dxs, pvec, pmat = backward()
    for name, t in {"g_dw": g_dw, "dxs": dxs, "pvec": pvec, "pmat": pmat}.items():
        assert torch.isfinite(t).all(), f"{name} has unwritten values"
    x, gain, shift, be, s1, s2, s_out, w_de, w_dc = leaves
    # The kernels sum in fp32 in another order, so a few values land on the other side of a
    # rounding (a bf16 ulp of z, pre or m, or one code step of e): under 1% of the values each move
    # by a small multiple of 2^-8. The bound is 2% of the norm.
    tol = 2e-2
    assert rel(g_dw, x.grad) < tol, "g_dw"
    pv = pvec.double().sum(0)
    assert rel(pv[:cv], gain.grad) < tol, "gain"
    assert rel(pv[cv : 2 * cv], shift.grad) < tol, "shift"
    assert rel(pv[2 * cv : 2 * cv + ev], be.grad) < tol, "be"
    # A scale gradient is the sum of its range of pvec (s_out C, s1 C, s2 E), as `glue` sums it.
    g_sout, g_s1, g_s2 = (t.sum().item() for t in pv[2 * cv + ev :].split([cv, cv, ev]))
    # The scale gradients sum LSQ terms that partly cancel; 3% of the sum, plus 1e-3 for sums
    # near 0.
    for name, got, s in (("s1", g_s1, s1), ("s2", g_s2, s2)):
        assert abs(got - s.grad.item()) < 3e-2 * abs(s.grad.item()) + 1e-3, name
    if not post:
        # The s_out gradient sums gy (code - v): rounding residuals that mostly cancel. Its bound
        # is 1% of the sum of their magnitudes.
        v = m_ref / s_out.detach()
        r = torch.round(v)
        terms = gy.double() * (r.clamp(-128, 127) - torch.where(r.abs() <= 127, v, 0.0))
        err = abs(g_sout - s_out.grad.item())
        assert err < 1e-2 * terms.abs().sum().item(), "s_out"
    p_de, p_dc = pmat.double().sum(0).split([w_de.numel(), w_dc.numel()])
    assert rel(p_de.view(w_de.shape), w_de.grad) < tol, "De"
    assert rel(p_dc.view(w_dc.shape), w_dc.grad) < tol, "Dc"
    if post:
        # fp32 against fp64 from the same m, apart from the few flipped values of m.
        assert rel(dxs, g_y) < 1e-2, "skip gradient"
