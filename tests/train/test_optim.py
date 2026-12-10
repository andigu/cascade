"""Muon: Newton-Schulz, the NorMuon update, matrix views, Lion and the step (CPU)."""

import pytest
import torch
from helpers import normuon_oracle, quintic_oracle, rel

from cascade.train.optim import Muon, newton_schulz, normuon_update

# bf16 keeps 8 significant bits (relative step 2^-8 = 4e-3). One bf16 rounding of the update, and
# the norms around it, stay within a few of those steps.
BF16_TOL = 2e-2
# Newton-Schulz rounds 15 products to bf16, and each step multiplies a perturbation of a small
# singular value by up to a = 3.44. Measured agreement with fp64 is 3-4%; a 3% change of one
# coefficient moves the result by over 10%.
NS_TOL = 5e-2


@pytest.mark.parametrize(
    "shape", [(16, 48), (48, 16), (32, 32), (3, 8, 24)], ids=lambda s: "x".join(map(str, s))
)
def test_newton_schulz_maps_singular_values_through_the_quintic(shape):
    torch.manual_seed(0)
    g = torch.randn(shape)
    assert rel(newton_schulz(g), quintic_oracle(g)) < NS_TOL


def test_newton_schulz_acts_on_each_matrix_alone():
    torch.manual_seed(1)
    g = torch.randn(4, 8, 24) * torch.tensor([1.0, 10.0, 0.1, 3.0]).view(4, 1, 1)
    batched = newton_schulz(g)
    for i in range(4):
        torch.testing.assert_close(batched[i], newton_schulz(g[i]), rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(1, 16, 48), (2, 48, 16)], ids=lambda s: "x".join(map(str, s)))
def test_first_normuon_step_equalizes_rows_and_keeps_the_norm(shape):
    """From zero state, every row of the update has the same norm, and the update has the norm of
    the orthogonalized gradient times sqrt(max(1, rows / cols))."""
    torch.manual_seed(2)
    g = torch.randn(shape) * torch.linspace(0.1, 3.0, shape[1]).view(1, -1, 1)
    k, rows, cols = shape
    update = normuon_update(g.clone(), torch.zeros(shape), torch.zeros(k, rows, 1)).double()
    row_norms = update.norm(dim=-1)
    torch.testing.assert_close(row_norms, row_norms.mean(-1, keepdim=True).expand_as(row_norms),
                               rtol=BF16_TOL, atol=0)  # fmt: skip
    expected = quintic_oracle(g).norm(dim=(-2, -1)) * max(1.0, rows / cols) ** 0.5
    torch.testing.assert_close(update.norm(dim=(-2, -1)), expected, rtol=BF16_TOL, atol=0)


def test_normuon_matches_an_fp64_oracle_over_several_steps():
    """Over 4 steps from a nonzero state, the update follows an fp64 NorMuon with betas
    (0.95, 0.95): Nesterov momentum, Newton-Schulz, then the row second-moment normalization."""
    torch.manual_seed(7)
    k, rows, cols = 2, 16, 40
    row_scale = torch.linspace(0.2, 3.0, rows).view(1, -1, 1)
    momentum = torch.randn(k, rows, cols) * row_scale
    second = torch.rand(k, rows, 1) * 1e-2
    ref_mom, ref_sec = momentum.double(), second.double()
    for _ in range(4):
        g = torch.randn(k, rows, cols) * row_scale
        update = normuon_update(g.clone(), momentum, second)
        expected, ref_mom, ref_sec = normuon_oracle(g, ref_mom, ref_sec)
        assert rel(update, expected) < NS_TOL


def tagged(t: torch.Tensor, shape: tuple[int, int, int]):
    """A parameter of t and its Muon shape."""
    return torch.nn.Parameter(t.clone()), shape


def _muon_step(tagged_params, grads, lr=0.05, wd=0.0, steps=2):
    opt = Muon(dict(tagged_params), [], muon_lr=lr, lion_lr=0.0, weight_decay=wd)
    params = [p for p, _ in tagged_params]
    for step_grads in grads[:steps]:
        for p, g in zip(params, step_grads):
            p.grad = g.clone()
        opt.step()
    return [p.detach() for p in params]


def test_muon_updates_each_matrix_alone():
    """A (2 o, i) parameter viewed as (2, o, i), batched with an (o, i) parameter in one step,
    matches three single-matrix optimizers."""
    torch.manual_seed(3)
    o, i = 6, 10
    a0, b0 = torch.randn(2 * o, i), torch.randn(o, i)
    grads = [[torch.randn(2 * o, i) * (1 + 5 * s), torch.randn(o, i)] for s in range(2)]
    together = _muon_step([tagged(a0, (2, o, i)), tagged(b0, (1, o, i))], grads)
    alone = [
        _muon_step([tagged(w, (1, o, i))], [[g[j][rows]] for g in grads])[0]
        for w, j, rows in ((a0[:o], 0, slice(0, o)), (a0[o:], 0, slice(o, None)), (b0, 1, slice(None)))
    ]  # fmt: skip
    torch.testing.assert_close(together[0], torch.cat(alone[:2]), rtol=0, atol=0)
    torch.testing.assert_close(together[1], alone[2], rtol=0, atol=0)


def test_muon_increment_is_minus_lr_times_a_bf16_update():
    """The update adds in fp32: the increment divided by -lr lies on the bf16 grid."""
    torch.manual_seed(5)
    lr = 1 / 3  # not a power of two, so a bf16 rounding of lr * u leaves the grid
    p = tagged(torch.zeros(16, 24), (1, 16, 24))
    (inc,) = _muon_step([p], [[torch.randn(16, 24)]], lr=lr, steps=1)
    assert inc.dtype == torch.float32
    u = inc / -lr
    # fp32 division brings back a bf16 value to within 2 ulp of fp32 (2^-22 relative).
    torch.testing.assert_close(u, u.bfloat16().float(), rtol=2**-22, atol=0)


def test_lion_follows_the_sign_rule_by_hand():
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.5, 0.25]))
    opt = Muon({}, [p], muon_lr=0.0, lion_lr=0.1, weight_decay=0.5)
    # Step 1, m = 0: p <- p (1 - 0.1 * 0.5) - 0.1 sign(0.1 g); m <- 0.01 g.
    p.grad = torch.tensor([0.3, -0.1, 0.0, -4.0])
    opt.step()
    torch.testing.assert_close(p.detach(), torch.tensor([0.85, -1.8, 0.475, 0.3375]))
    # Step 2, m = [0.003, -0.001, 0, -0.04]: 0.9 m + 0.1 g has the sign of m where g is small
    # and of g where g is large.
    p.grad = torch.tensor([-0.02, 0.5, 0.0, 1.0])
    opt.step()
    torch.testing.assert_close(
        p.detach(), torch.tensor([0.7075, -1.81, 0.45125, 0.220625]), rtol=1e-6, atol=1e-7
    )


def test_scales_take_no_weight_decay():
    """With zero gradients only weight decay acts: Muon and Lion shrink by 1 - lr wd, the scales
    keep their values."""
    w, b, s = (torch.nn.Parameter(torch.full(shape, 2.0)) for shape in ((4, 6), (3,), (2,)))
    opt = Muon({w: (1, 4, 6)}, [b], [s], muon_lr=0.1, lion_lr=0.01, weight_decay=0.5)
    opt.step()
    torch.testing.assert_close(w.detach(), torch.full((4, 6), 2.0 * (1 - 0.1 * 0.5)))
    torch.testing.assert_close(b.detach(), torch.full((3,), 2.0 * (1 - 0.01 * 0.5)))
    torch.testing.assert_close(s.detach(), torch.full((2,), 2.0))


def test_clipping_matches_clip_grad_norm():
    """The step with max_grad_norm equals a step on gradients clipped by clip_grad_norm_. The
    first step clips; the second, with small gradients, does not."""
    torch.manual_seed(6)
    w0, b0 = torch.randn(8, 12), torch.randn(5)
    grads = [[torch.randn(8, 12) * 10, torch.randn(5) * 10], [torch.randn(8, 12) * 0.01,
             torch.randn(5) * 0.01]]  # fmt: skip
    results = []
    for inside in (True, False):
        w, b = torch.nn.Parameter(w0.clone()), torch.nn.Parameter(b0.clone())
        opt = Muon({w: (1, 8, 12)}, [b], muon_lr=0.02, lion_lr=0.01, weight_decay=0.1,
                   max_grad_norm=1.0 if inside else None)  # fmt: skip
        for gw, gb in grads:
            w.grad, b.grad = gw.clone(), gb.clone()
            if not inside:
                torch.nn.utils.clip_grad_norm_([w, b], 1.0)
            opt.step()
        results.append((w.detach(), b.detach()))
    # Scaling inside the update and before it round differently in fp32.
    for x, y in zip(*results):
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
