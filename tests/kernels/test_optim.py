"""The fused Muon update (`kernels.optim.muon`) against the PyTorch update and the fp64 oracle.

`normuon_oracle` runs NorMuon in fp64 with Newton-Schulz through the SVD. bf16 Newton-Schulz
lands within FP64_TOL of it; the tile path rounds where `normuon_update` rounds, so the two also
agree within PAIR_TOL.
"""

import pytest
import torch
from helpers import normuon_oracle, rel

from cascade.train import optim

muon_kernel = optim.muon_kernel

# Matrix stacks (k, rows, cols) for each route of the fused kernel: tiles (wide, tall, k > 1),
# the split kernel, and cuBLAS (short side >= BMM_MIN), wide and tall.
SHAPES = [
    (3, 32, 64), (1, 16, 128), (2, 64, 32), (5, 8, 100),
    (4, 48, 200), (1, 200, 48),
    (2, 256, 384), (1, 384, 256),
]  # fmt: skip
FP64_TOL, PAIR_TOL = 5e-2, 2e-2


@pytest.mark.parametrize("route", ["default", "cublas", "split"])
def test_fused_update_matches_reference(route, monkeypatch):
    if route != "default":
        monkeypatch.setattr(muon_kernel, "BMM_MIN", 0 if route == "cublas" else 1 << 30)
        monkeypatch.setattr(muon_kernel, "SPLIT_MAX_PROGRAMS", 1 << 30)
    bad = {}
    for shape in SHAPES:
        torch.manual_seed(0)
        k, rows, _ = shape
        g = torch.randn(shape, device="cuda")
        mom = torch.randn(shape, device="cuda") * 0.1
        sec = torch.rand(k, rows, 1, device="cuda") * 1e-2
        truth = normuon_oracle(g, mom, sec)[0]
        ref = optim.normuon_update(g.clone(), mom.clone(), sec.clone())
        p = torch.zeros(shape, device="cuda")
        one = torch.ones((), device="cuda")
        muon_kernel.fused_muon([(p, g.clone(), mom.clone(), sec.clone())], optim.MUON_BETAS, one,
                               -one, joins=[])  # fmt: skip
        torch.cuda.synchronize()  # the update runs on side streams
        p = -p
        errs = (rel(ref, truth), rel(p, truth), rel(p, ref))
        if not (
            errs[0] < FP64_TOL and errs[1] < FP64_TOL and (errs[2] < PAIR_TOL or errs[1] < errs[0])
        ):
            bad[shape] = errs
    assert not bad, bad


def test_tile_kernel_adds_in_fp32():
    """The tile path adds -lr times its bf16 update in fp32: the increment over -lr is bf16."""
    torch.manual_seed(1)
    shape = (3, 32, 64)
    p = torch.zeros(shape, device="cuda")
    lr = torch.tensor(1 / 3, device="cuda")
    one = torch.ones((), device="cuda")
    g, mom, sec = (
        torch.randn(shape, device="cuda"),
        torch.zeros(shape, device="cuda"),
        torch.zeros(3, 32, 1, device="cuda"),
    )
    muon_kernel.fused_muon([(p, g, mom, sec)], optim.MUON_BETAS, one, -lr, joins=[])
    torch.cuda.synchronize()  # the update runs on side streams
    u = p / -lr
    # fp32 division brings a bf16 value back to within 2 fp32 ulps.
    torch.testing.assert_close(u, u.bfloat16().float(), rtol=2**-22, atol=0)


def test_optimizer_fused_matches_reference(monkeypatch):
    """Three clipped steps of Muon with the fused kernel and with the PyTorch update. Both run
    under the CUDA graph, where the gradients keep their addresses and the kernel applies."""
    torch.manual_seed(2)
    src = [(torch.randn(k * m, n) / 8, (k, m, n)) for k, m, n in SHAPES] + [(torch.randn(64), None)]
    grads = [[torch.randn(w.shape, device="cuda") * 3 for w, _ in src] for _ in range(3)]
    results = []
    for fused in (True, False):
        monkeypatch.setattr(muon_kernel, "_tables", {})
        if not fused:
            monkeypatch.setattr(muon_kernel, "supported", lambda *a: False)
        ps = [torch.nn.Parameter(w.cuda().clone()) for w, _ in src]
        shapes = {p: shape for p, (_, shape) in zip(ps[:-1], src)}
        opt = optim.Muon(
            shapes, ps[-1:], muon_lr=1e-2, lion_lr=1e-3,
            weight_decay=0.1, max_grad_norm=1.0, cuda_graph=True,
        )  # fmt: skip
        for step_grads in grads:
            for p, g in zip(ps, step_grads):
                p.grad = g.clone()
            opt.step()
        results.append(ps)
        assert bool(muon_kernel._tables) == fused  # the kernel ran, or did not
    for (w, shape), a, b in zip(src, *results):
        batched = shape is not None and muon_kernel._route(*shape[1:])[2]
        tol = FP64_TOL if batched else PAIR_TOL
        assert rel(a - w.cuda(), b - w.cuda()) < tol, shape


def test_clip_scale_matches_clip_grad_norm():
    torch.manual_seed(3)
    grads = [torch.randn(n, device="cuda") for n in (7, 1 << 16, 100_003, 1)]
    norm = torch.linalg.vector_norm(torch.cat(grads)).item()
    for max_norm in (norm / 3, norm * 3):
        for _ in range(2):  # the kernel resets its counter for the next call
            got = muon_kernel.clip_scale(grads, max_norm).item()
            assert got == pytest.approx(min(1.0, max_norm / (norm + 1e-6)), rel=1e-6)
