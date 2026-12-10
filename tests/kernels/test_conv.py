"""The Triton stencil convolutions (`kernels.conv`) agree with `stencil.stencil_conv`.

`bb.bb_conv` runs BB stencils on their torus lattice, and `stencil.stencil_conv` runs any
stencil from index tables. The oracle is `stencil_conv` in fp64 on the values a kernel sees: x
and the output gradient as given, and the weight rounded to the dtype of x, as the kernels round
it. A kernel accumulates n products in fp32 and rounds its result once to the output dtype. With
unit roundoff u_out of the output dtype and 2^-23 per fp32 add, every element obeys

    |kernel - oracle| <= (u_out + n 2^-23) * oracle(|x|, |w|, |g|),

the standard bound of a floating-point sum. A wrong tap, time step, type, source type or table
entry gives errors of the size of the output itself.
"""

import copy

import pytest
import torch
from helpers import FP32_ADD, UNIT_ROUNDOFF

from cascade.model.blocks import Features, build_block
from cascade.model.kernels.conv import Lattice, bb, plan
from cascade.model.kernels.conv import stencil as table
from cascade.model.presets import DecoderConfig
from cascade.model.stencil import bb_stencils, stencil_conv, surface_stencils
from cascade.simulate.codes import BB_CODES, SurfaceCode

C = 64  # the convolution width of the cascade recipes


def stencil(name: str):
    """(stencil, input sites, frames) of a named stencil: a surface trunk or head stencil at
    d + 1 frames, or a BB stencil at the frames of its cascade recipe (rounds + 1)."""
    if name.startswith("surface"):
        d = int(name.split("_")[1][1:])
        st = surface_stencils(SurfaceCode(d))
        return (st.head if name.endswith("head") else st.trunk[0]), (d + 1) ** 2, d + 1
    code, half = name.split("_", 1)
    st = bb_stencils(BB_CODES[code]).trunk[["check_to_data", "data_to_check"].index(half)]
    return st, len(st.neighbors), {"bb72": 7, "bb144": 13}[code]


def oracle(st, x, w, g):
    """(y, dx, dw) of `stencil_conv` in fp64."""
    nb = torch.from_numpy(st.neighbors).to(x.device)
    types = torch.from_numpy(st.target_type).to(x.device)
    x = x.double().requires_grad_()
    w = w.double().requires_grad_()
    y = stencil_conv(x, w, st, nb, types)
    dx, dw = torch.autograd.grad(y, (x, w), g.double())
    return y.detach(), dx, dw


# (kernel, stencil, channels): BB stencils on `bb_conv` at C and bb144 also at 2 C, and the table
# kernel on the surface trunk and head, a BB stencil, and 4 C channels in fp32, which needs the
# channel chunks in the pipelined loop (unrolled chunks would overflow the shared memory of an
# A100). The surface head reads only some of the grid sites, so the others get a zero gradient.
CASES = [
    *[("bb", f"bb72_{h}", C) for h in ("check_to_data", "data_to_check")],
    *[("bb", f"bb144_{h}", c) for h in ("check_to_data", "data_to_check") for c in (C, 2 * C)],
    ("table", "surface_d3_trunk", C),
    ("table", "surface_d7_trunk", C),
    ("table", "surface_d7_head", C),
    ("table", "bb72_data_to_check", C),
    ("table", "surface_d3_trunk", 4 * C),
]


def _deterministic_cases():
    """Each case with and without deterministic mode, except bb144 on `bb_conv`: deterministic
    mode runs one fixed config for every code, so bb72 covers it."""
    for kernel, name, c in CASES:
        for det in (False, True):
            if not (det and name.startswith("bb144")):
                yield pytest.param(kernel, name, c, det, id=f"{kernel}-{name}-C{c}-det{int(det)}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("kernel, name, c, deterministic", list(_deterministic_cases()))
def test_conv_forward_and_gradients_match_stencil_conv(
    kernel, name, c, deterministic, dtype, monkeypatch
):
    """The convolution, its input gradient and its weight gradient match the fp64 stencil_conv
    within the rounding bound.

    In deterministic mode (`train.deterministic` sets cudnn.deterministic) the kernels run a
    fixed config without autotuning, so the autotuners cache no choice, and a rerun gives the
    same bits.
    """
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", deterministic)
    mod = bb if kernel == "bb" else table
    tuners = (mod._conv_kernel, mod._wgrad_kernel)
    for tuner in tuners:
        tuner.cache.clear()
    st, s_in, frames = stencil(name)
    p = (plan(st) if kernel == "bb" else table.Plan(st)).cuda()
    assert isinstance(p, Lattice) == (kernel == "bb")
    gen = torch.Generator(device="cuda").manual_seed(0)
    b = 3
    x = torch.randn(b, frames, s_in, c, device="cuda", generator=gen).to(dtype)
    w = torch.randn(st.types, c, st.time_taps, st.taps, c, device="cuda", generator=gen)
    g = torch.randn(b, st.frames_out(frames), len(st.neighbors), c, device="cuda", generator=gen)
    g = g.to(dtype)

    def run():
        xk, wk = x.clone().requires_grad_(), w.clone().requires_grad_()
        if kernel == "bb":
            y = bb.bb_conv(xk, wk, p.deltas, p.l, p.m, p.src, p.pad)
        else:
            y = table.stencil_conv(xk, wk, p)
        # Fill freed memory with NaN, so that an output element the kernels skip shows up.
        [torch.full_like(x, float("nan")) for _ in range(4)]
        return (y, *torch.autograd.grad(y, (xk, wk), g))

    y, dx, dw = run()
    if deterministic:
        assert all(not tuner.cache for tuner in tuners), "a kernel autotuned"
        for label, first, again in zip(("y", "dx", "dw"), (y, dx, dw), run()):
            assert torch.equal(first, again), f"{label} differs between two deterministic runs"

    w_seen = w.to(dtype)
    want = oracle(st, x, w_seen, g)
    scale = oracle(st, x.abs(), w_seen.abs(), g.abs())
    nb = st.neighbors
    reads = max(int((nb == s).sum()) for s in range(s_in))  # the most taps that read one site
    rows = b * st.frames_out(frames) * (len(nb) // 2 if kernel == "bb" else len(nb))
    terms = {
        "y": st.time_taps * st.taps * c,  # time taps x taps x input channels
        "dx": st.time_taps * reads * c,  # the entries that read a site x output channels
        "dw": rows,  # bb_conv: the rows of one target type; the table kernel: every row
    }
    u_out = {"y": UNIT_ROUNDOFF[dtype], "dx": UNIT_ROUNDOFF[dtype], "dw": UNIT_ROUNDOFF[w.dtype]}
    for label, got, ref, ref_abs in zip(terms, (y, dx, dw), want, scale):
        assert got.dtype == (w.dtype if label == "dw" else dtype)
        bound = (u_out[label] + terms[label] * FP32_ADD) * ref_abs
        ratio = ((got.double() - ref).abs() / bound.clamp_min(1e-300)).max().item()
        assert ratio <= 1, f"{label}: error up to {ratio:.3g} x the rounding bound"


@pytest.fixture
def full_fp32():
    """Full fp32 convolutions. `restore_torch_flags` (conftest.py) resets it."""
    torch.backends.cudnn.allow_tf32 = False


# (code, block, kernels the step must launch). The inverted step at E = 4 C runs its BatchNorms
# on the PyTorch path; the bottleneck block runs them on `norm.batchnorm`.
BLOCKS = [
    ("bb72", "bottleneck", ("_conv_kernel", "_wgrad_kernel", "_stats", "_grad_sums")),
    ("surface_d5", "inverted", ("_conv_kernel", "_wgrad_kernel")),
    ("surface_d5", "bottleneck", ("_conv_kernel", "_wgrad_kernel", "_stats", "_grad_sums")),
]


@torch._inductor.config.patch(force_disable_caches=True)
@pytest.mark.parametrize("code, kind, launched", BLOCKS, ids=[f"{c}-{k}" for c, k, _ in BLOCKS])
def test_compiled_block_step_replays_under_cuda_graph(
    full_fp32, graph_replay, code, kind, launched
):
    """A compiled trunk block step in training mode (forward, backward and the running
    statistics), captured in a CUDA graph, replays on new input to the CPU block, which runs the
    PyTorch convolution and BatchNorm. The GPU block runs the Triton kernels: a profile of two
    warmup steps holds them.

    All paths run in fp32; the relative tolerance 1e-4 covers the fp32 rounding of sums of up to
    about 10^4 terms per layer, in a different order on each device. The Inductor caches are
    off: their keys miss edits to the Triton kernel source.
    """
    torch.manual_seed(0)
    if code == "bb72":
        stencils, frames, sites = bb_stencils(BB_CODES["bb72"]).trunk, 7, 72
    else:
        d = int(code.split("_d")[1])
        stencils, frames, sites = surface_stencils(SurfaceCode(d)).trunk, d + 1, (d + 1) ** 2
    config = DecoderConfig("cascade", width=C, depth=1, block=kind, expansion=4)
    block = build_block(config, stencils, residual=True)
    with torch.no_grad():
        for name, p in block.named_parameters():
            if name.endswith("gamma"):
                p.uniform_(0.5, 1.5)
    cpu = copy.deepcopy(block)
    gpu = block.cuda()
    params = list(gpu.parameters())
    step_fn = torch.compile(gpu)
    x0 = torch.randn(4, frames, sites, config.residual_width, device="cuda", requires_grad=True)
    x1 = torch.randn_like(x0)
    g = torch.randn_like(x0)

    def step():
        out = step_fn(Features(x0)).values
        return [out.detach(), *torch.autograd.grad((out * g).sum(), [x0, *params])]

    graph, captured, names = graph_replay(step)
    # The capture runs no kernels, so the replay is the fifth training step of the GPU block;
    # give the CPU block the state after four.
    stats = {k: v.clone() for k, v in gpu.state_dict().items()}
    with torch.no_grad():
        x0.copy_(x1)
    graph.replay()
    torch.cuda.synchronize()

    cpu.load_state_dict({k: v.cpu() for k, v in stats.items()})
    xc = x1.detach().cpu().requires_grad_()
    out = cpu(Features(xc)).values
    want = [out.detach(), *torch.autograd.grad((out * g.cpu()).sum(), [xc, *cpu.parameters()])]
    labels = ["out", "x.grad", *(f"{n}.grad" for n, _ in cpu.named_parameters())]
    for label, got, ref in zip(labels, captured, want, strict=True):
        err = (got.cpu() - ref).abs().max().item()
        assert err <= 1e-4 * ref.abs().max().item(), f"{label}: error {err:.3g}"
    for name, buf in cpu.state_dict().items():
        got = gpu.state_dict()[name].cpu()
        assert torch.allclose(got.double(), buf.double(), rtol=1e-4, atol=1e-6), name
    for kernel in launched:  # Inductor may suffix the name: _conv_kernel_1
        assert any(kernel in n for n in names), f"the step launches no {kernel}: {names}"
