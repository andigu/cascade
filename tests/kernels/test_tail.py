"""The GRU kernels of the tail (`kernels.tail`) agree with the PyTorch tail.

The Triton GRU of the float tail (`last_state`): the oracle is the PyTorch tail (`Tail.forward`
on the CPU) in fp64, on the same weights and input. The PyTorch tail in the kernel's dtype and
product precision sets the error scale: the kernel rounds the same products and sums in another
order, so its error against the oracle stays within a few times the PyTorch error. The kernel
keeps the gates in fp32, so in bf16 it rounds less often than the PyTorch tail. A floor of 16
units of roundoff of the scale covers outputs whose PyTorch error happens to be near zero.

The table-gate GRU scan of the quantized tail (`gru_scan`) runs forward and backward against the
PyTorch loop in fp32, within a small multiple of the effect of a 1e-6 change of W_ih.
"""

import copy

import pytest
import torch
from helpers import UNIT_ROUNDOFF, kernel_names

from cascade.model.kernels import runtime
from cascade.model.kernels.tail import gru as gru_tail
from cascade.model.stencil import bb_stencils
from cascade.model.tail import GRU, Tail
from cascade.simulate.codes import BB_CODES

# Code -> (rounds of its cascade recipe, residual width of a bottleneck tail at expansion 4). The
# GRU input and state size are width // 4.
SHAPES = {"bb72": (6, 256), "bb144": (12, 512)}


def names(tail) -> list[str]:
    """The names of the outputs of `outputs`."""
    return ["logits", "h", "u.grad", *(f"{n}.grad" for n, _ in tail.named_parameters())]


@pytest.fixture
def tf32():
    """TF32 products. `restore_torch_flags` (conftest.py) resets the precision."""
    torch.set_float32_matmul_precision("high")


def problem(code: str, batch: int = 2, seed: int = 0, narrow: bool = True):
    """(tail, u, pool, g, gh) on the CPU in fp32: the tail of the code's recipe, its site
    features u, its pool weights, and the gradients of the logits and the final state.

    `narrow` takes the recipe's GRU input size width // 4, so the tail has `down`; otherwise
    the GRU input size is the width.
    """
    torch.manual_seed(seed)
    rounds, c = SHAPES[code]
    pool = torch.from_numpy(bb_stencils(BB_CODES[code]).pool_weight)
    k, s = pool.shape
    p = c // 4 if narrow else c
    tail = Tail(c, c // 4, "silu", lut=False, readout_base=128, gru_input=p)
    return (
        tail,
        torch.randn(batch, rounds, s, c),
        pool,
        torch.randn(batch, k),
        torch.randn(batch * k, c // 4),
    )


def outputs(
    tail, u, pool, g, gh, device: str, dtype: torch.dtype, autocast: bool = False
) -> list[torch.Tensor]:
    """(logits, final state, gradients of u and of every parameter) of the tail on a device.

    With `autocast` the tail and u stay fp32 and the tail runs under autocast to `dtype`.
    """
    stored = torch.float32 if autocast else dtype
    tail = copy.deepcopy(tail).to(device, stored)
    u = u.to(device, stored).requires_grad_()
    with torch.autocast(device, dtype, enabled=autocast):
        logits, h = tail(u, pool.to(device, stored))
    loss = (logits * g.to(device, stored)).sum() + (h.to(stored) * gh.to(device, stored)).sum()
    grads = torch.autograd.grad(loss, [u, *tail.parameters()])
    return [logits.detach(), h.detach(), *grads]


def check(got, case, dtype, ref=None) -> None:
    """Assert that each output of `got` meets the bound of the module docstring. `ref` holds
    the PyTorch outputs that set the error scale; by default those of the tail on the CPU.
    """
    oracle = outputs(*case, "cpu", torch.float64)
    ref = outputs(*case, "cpu", dtype) if ref is None else ref
    for name, a, r, o in zip(names(case[0]), got, ref, oracle, strict=True):
        scale = o.abs().max().item()
        ref_err = (r.cpu().double() - o).abs().max().item()
        err = (a.cpu().double() - o).abs().max().item()
        bound = 4 * ref_err + 16 * UNIT_ROUNDOFF[dtype] * scale
        assert err <= bound, f"{name}: error {err:.3g} > bound {bound:.3g} (PyTorch {ref_err:.3g})"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize(
    "code, narrow",
    [("bb72", True), ("bb72", False), ("bb144", True)],
    ids=["bb72", "bb72-full", "bb144"],
)
def test_kernel_tail_matches_the_pytorch_tail(code, narrow, dtype):
    """On CUDA the tail runs the kernels, and its logits, final state, and the gradients of
    its input and of every parameter match the PyTorch tail within the rounding bound, with and
    without `down`.
    """
    case = problem(code, narrow=narrow)
    got = outputs(*case, "cuda", dtype)
    names = kernel_names(lambda: outputs(*case, "cuda", dtype))
    assert any(n.startswith("_cell_kernel") for n in names), "no kernel ran"
    check(got, case, dtype)


def test_tf32_kernel_tail_matches_the_tf32_pytorch_tail(monkeypatch, tf32):
    """An fp32 tail with TF32 on runs the kernel's TF32 products. The PyTorch tail on CUDA under
    TF32, with the kernels off, sets the error scale: the CPU tail does not round to TF32.
    """
    case = problem("bb144")
    got = outputs(*case, "cuda", torch.float32)
    monkeypatch.setattr(runtime, "available", lambda: False)
    check(got, case, torch.float32, outputs(*case, "cuda", torch.float32))


def test_autocast_kernel_tail_matches_the_autocast_pytorch_tail(monkeypatch):
    """Training runs the tail of fp32 weights under bf16 autocast, so its products read bf16.
    The PyTorch tail on CUDA under the same autocast, with the kernels off, sets the error
    scale.
    """
    case = problem("bb144")
    got = outputs(*case, "cuda", torch.bfloat16, autocast=True)
    names = kernel_names(lambda: outputs(*case, "cuda", torch.bfloat16, autocast=True))
    assert any(n.startswith("_cell_kernel") for n in names), "no kernel ran"
    monkeypatch.setattr(runtime, "available", lambda: False)
    ref = outputs(*case, "cuda", torch.bfloat16, autocast=True)
    check(got, case, torch.bfloat16, ref)


def test_deterministic_tail_runs_a_fixed_config(monkeypatch):
    """In deterministic mode (`train.deterministic` sets cudnn.deterministic) the kernel runs a
    fixed config without autotuning, two runs give the same bits, and the results meet the bound.
    """
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    gru_tail._cell_kernel.cache.clear()
    case = problem("bb72")
    first = outputs(*case, "cuda", torch.float32)
    again = outputs(*case, "cuda", torch.float32)
    assert not gru_tail._cell_kernel.cache, "the kernel autotuned"
    for name, a, b in zip(names(case[0]), first, again, strict=True):
        assert torch.equal(a, b), f"{name} differs between two deterministic runs"
    check(first, case, torch.float32)


@torch._inductor.config.patch(force_disable_caches=True)
def test_compiled_tail_replays_under_cuda_graph(graph_replay):
    """A compiled tail step (forward and backward on CUDA), captured in a CUDA graph after an
    eager warmup, replays on new input to the results of the uncompiled tail on that input.

    Both paths run the same kernels and configs; torch.compile may sum the readout in another
    order, so the tolerance is 64 units of fp32 roundoff of each output's scale.
    """
    tail, u0, pool, g, _ = problem("bb72", batch=3)
    tail, pool, g = tail.cuda(), pool.cuda(), g.cuda()
    params = list(tail.parameters())
    step_fn = torch.compile(tail)
    u = u0.cuda().requires_grad_()

    def step():
        logits, _ = step_fn(u, pool)
        return [logits.detach(), *torch.autograd.grad((logits * g).sum(), [u, *params])]

    graph, captured, names = graph_replay(step)
    assert any(n.startswith("_cell_kernel") for n in names), "no kernel ran"
    new = torch.randn_like(u)
    with torch.no_grad():
        u.copy_(new)
    graph.replay()
    torch.cuda.synchronize()

    un = new.clone().requires_grad_()
    logits, _ = tail(un, pool)
    want = [logits.detach(), *torch.autograd.grad((logits * g).sum(), [un, *params])]
    labels = ["logits", "u.grad", *(f"{n}.grad" for n, _ in tail.named_parameters())]
    for label, a, w in zip(labels, captured, want, strict=True):
        err = (a - w).abs().max().item()
        assert err <= 64 * 2.0**-24 * w.abs().max().item(), f"{label}: error {err:.3g}"


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-30)).item()


def test_gru_scan_matches_reference(monkeypatch):
    """The table-gate GRU scan, forward and backward, against the PyTorch loop in fp32. Its
    error stays below 10 times the effect of scaling W_ih by 1 +- 1e-6, plus 1e-5: a few ulp of
    the sums over 32 terms and 21 rounds."""
    torch.manual_seed(0)
    gru = GRU(32, 32, lut=True).cuda()
    x = 2 * torch.randn(256, 21, 32, device="cuda")
    g = torch.randn(256, 21, 32, device="cuda")
    state = {k: v.clone() for k, v in gru.state_dict().items()}
    results = {}
    for path, scale in (("reference", 0.0), ("fused", 0.0), ("noise+", 1e-6), ("noise-", -1e-6)):
        gru.load_state_dict(state)
        with torch.no_grad():
            gru.weight_ih.mul_(1 + scale)
        gru.zero_grad(set_to_none=True)
        xi = x.clone().requires_grad_()
        with monkeypatch.context() as m:
            if path != "fused":
                m.setattr(runtime, "available", lambda: False)
            out = gru(xi)
        (out * g).sum().backward()
        results[path] = {"out": out.detach(), "x.grad": xi.grad}
        results[path] |= {f"{n}.grad": p.grad.clone() for n, p in gru.named_parameters()}
    bad = {}
    for k, ref in results["reference"].items():
        err = rel(results["fused"][k], ref)
        noise = max(rel(results[p][k], ref) for p in ("noise+", "noise-"))
        if err > 10 * noise + 1e-5:
            bad[k] = (err, noise)
    assert not bad, f"the scan differs beyond the noise: {bad}"


def test_tails_started_at_a_state_match_the_pytorch_tails(monkeypatch):
    """A stream window starts the tail at the previous window's state h0. The kernels start at
    zero, so both GRUs take their PyTorch loop on CUDA:

    - the float tail's logits and final state meet the rounding bound of the module docstring
      against the CPU tail started at the same h0;
    - the table-gate GRU gives the states of the PyTorch loop with the kernels off, within 1e-6.
    """
    tail, u, pool, _, gh = problem("bb72")
    h0 = torch.randn(gh.shape)

    def run(device, dtype):
        t = copy.deepcopy(tail).to(device, dtype)
        with torch.no_grad():
            return t(u.to(device, dtype), pool.to(device, dtype), h0.to(device, dtype))

    oracle, ref = run("cpu", torch.float64), run("cpu", torch.float32)
    for name, a, r, o in zip(("logits", "h"), run("cuda", torch.float32), ref, oracle, strict=True):
        scale = o.abs().max().item()
        ref_err = (r.double() - o).abs().max().item()
        err = (a.cpu().double() - o).abs().max().item()
        bound = 4 * ref_err + 16 * UNIT_ROUNDOFF[torch.float32] * scale
        assert err <= bound, f"{name}: error {err:.3g} > bound {bound:.3g}"

    torch.manual_seed(0)
    gru = GRU(32, 32, lut=True).cuda()
    x, s0 = 2 * torch.randn(256, 21, 32, device="cuda"), torch.randn(256, 32, device="cuda")
    with torch.no_grad():
        got = gru(x, s0)
        monkeypatch.setattr(runtime, "available", lambda: False)
        want = gru(x, s0)
    assert rel(got, want) <= 1e-6, f"table GRU: {rel(got, want):.3g}"
