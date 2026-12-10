"""The rapids training kernels match the PyTorch reference path of the decoder.

Each case builds the decoder of one rapids recipe at depth 2, sets its scales from one batch,
and runs one training forward and backward five times:

- "reference": the PyTorch code (the kernels off) under bf16 autocast;
- "fused": `fused.forward` and the GRU scan kernel, as training on CUDA runs them;
- two "noise" runs: the reference with every BatchNorm gain and every expand bias scaled by
  1 + 1e-6 and 1 - 1e-6;
- "fp32": the reference without autocast, which bounds the scale gradients.

The inputs take few distinct values and pass several roundings (INT8 codes, table gates), so a
change in the last bits of a value flips many codes at once. The noise runs measure that effect
alone: a correct kernel differs from the reference by a small multiple of it. The test compares
the logits, every gradient, and the running statistics.
"""

import contextlib

import pytest
import torch
import torch.nn.functional as F
from helpers import kernel_names, make_config

from cascade.builders import build_code
from cascade.model.decoder import Decoder
from cascade.model.kernels import fused, runtime
from cascade.model.presets import DecoderConfig
from cascade.model.stencil import Torus

BATCH = 64
# The fused error of each tensor stays below FACTOR times the noise error plus a floor. The floor
# covers the bf16 products of the fused BB tail backward (about 1e-2 relative on the gradients
# that reach the trunk) and its TF32 forward; the other paths round as the reference does.
FACTOR, FLOOR, BB_FLOOR = 10.0, 1e-2, 3e-2
# An activation scale's (LSQ) gradient is one sum with much cancellation: its value moves by as
# much as itself between the bf16 and the fp32 reference. Its bound is LSQ_FACTOR times the larger
# of that spread and the noise error. The fused path rounds where the bf16 reference rounds, so
# its error stays a fraction of the spread; 4 covers the changed summation order.
LSQ_FACTOR = 4.0

# Recipe -> frames (a few rounds). Each recipe width runs its own kernel defines. A "-C" suffix
# sets another width: bb144 at C = 64 runs the BB tail at a width of no recipe.
CASES = {
    "rapids_surface_d3": 8,
    "rapids_surface_d7": 8,
    "rapids_surface_d11": 8,
    "rapids_surface_d15": 6,
    "rapids_surface_d19": 6,
    "rapids_color_d3": 10,
    "rapids_color_d7": 10,
    "rapids_color_d11": 8,
    "rapids_color_d15": 6,
    "rapids_bb144": 9,
    "rapids_bb144-C64": 9,
}


@contextlib.contextmanager
def reference_path():
    """Turn the kernels off, so the PyTorch reference runs on the GPU."""
    saved = runtime.available
    runtime.available = lambda: False
    try:
        yield
    finally:
        runtime.available = saved


def build(name: str, tmp_path):
    recipe, _, width = name.partition("-C")
    widths = [f"decoder.width={width}"] if width else []
    cfg = make_config(recipe, tmp_path, "decoder.depth=2", *widths)
    frames = CASES[name]
    torch.manual_seed(0)
    model = Decoder(build_code(cfg.code), DecoderConfig(**cfg.decoder)).cuda()
    rows = model.embedding.num_embeddings
    x = torch.randint(0, rows, (BATCH, frames, *model.grid), device="cuda")
    model.init_scales(x)
    with torch.no_grad():
        for n, p in model.named_parameters():
            # An expand bias moves the leaky threshold of its hidden unit.
            if n.endswith("expand_bias"):
                p.copy_(0.5 * torch.randn_like(p))
            # A larger gamma gives the residual branch more weight in the sum.
            if n.endswith("gamma"):
                p.uniform_(0.3, 1.0)
    k = model.pool_weight.shape[0]
    y = torch.randint(0, 2, (BATCH, k), device="cuda").float()
    return model.train(), x, y


def run(model, x, y, bf16: bool = True) -> dict:
    """One training step, under bf16 autocast or in fp32."""
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        logits = model(x)
    F.binary_cross_entropy_with_logits(logits, y).backward()
    res = {"logits": logits.detach().float()}
    res |= {f"{n}.grad": p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return res | {n: b.clone() for n, b in model.named_buffers() if "running" in n}


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-30)).item()


def compare(results: dict, floor: float) -> dict:
    """{tensor: (fused error, noise error)} for the tensors whose fused error exceeds the bound.

    A tensor's error is relative to its norm. An activation scale's (LSQ) gradient has an
    absolute error instead, bounded by `LSQ_FACTOR` times the larger of its noise error and its
    spread between the bf16 and the fp32 reference ("fp32"), plus a floor in units of the norm
    of all the scale gradients together. Without an fp32 run, the spread is 0.
    """
    ref = results["reference"]
    lsq = [k for k in ref if "log_scale" in k]
    unit = torch.stack([ref[k].float().reshape(()) for k in lsq]).norm().item() if lsq else 0.0
    bad = {}
    for k in ref:
        one = k in lsq
        errs = [
            (results[path][k].float() - ref[k].float()).abs().item()
            if one
            else rel(results[path][k], ref[k])
            for path in ("fused", "noise+", "noise-")
        ]
        err, noise = errs[0], max(errs[1:])
        if one and "fp32" in results:
            noise = max(noise, (results["fp32"][k].float() - ref[k].float()).abs().item())
        factor = LSQ_FACTOR if one else FACTOR
        if err > factor * noise + floor * (unit if one else 1.0):
            bad[k] = (err, noise)
    return bad


@pytest.mark.parametrize("name", list(CASES))
def test_fused_training_step_matches_reference(name, tmp_path):
    model, x, y = build(name, tmp_path)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert fused.applies(model, x), "the fused path does not run"
    torus = isinstance(model.trunk[0].steps[0].stencil.geometry, Torus)
    want = "bb" if torus else "head"
    if (model.config.width, model.config.width * model.config.expansion) in fused.PAD:
        want = None
    assert fused._head_kind(model.params()) == want, "the head falls back to the reference path"
    bad = compare(all_paths(model, x, y, model), BB_FLOOR if want == "bb" else FLOOR)
    assert not bad, f"the fused path differs beyond the noise: {bad}"


def all_paths(model, x, y, fused_model) -> dict:
    """The results of every path of the module docstring; "fused" runs fused_model, which is
    model or a compiled model."""
    state = {k: v.clone() for k, v in model.state_dict().items()}
    results = {}
    paths = (("reference", 0.0), ("fused", 0.0), ("noise+", 1e-6), ("noise-", -1e-6), ("fp32", 0.0))
    for path, scale in paths:
        model.load_state_dict(state)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n.endswith(("norm.weight", "expand_bias")):
                    p.mul_(1 + scale)
        if path == "fused":
            res = run(fused_model, x, y)  # a compiled model prefixes its names with _orig_mod.
            results[path] = {k.removeprefix("_orig_mod."): v for k, v in res.items()}
            continue
        with reference_path():
            results[path] = run(model, x, y, bf16=path != "fp32")
    return results


def test_compiled_fused_training_step_matches_reference(tmp_path):
    """The fused step of a shipped recipe, compiled as training compiles it, matches the
    reference path within the bounds of the eager fused step, and launches the fused ops."""
    torch._dynamo.reset()
    model, x, y = build("rapids_surface_d15", tmp_path)
    compiled = torch.compile(model)
    names = kernel_names(lambda: run(compiled, x, y))
    for kernel in ("dwconv", "rowfwd", "rowbwd", "_bwd_kernel"):
        assert any(kernel in n for n in names), f"the step launches no {kernel}: {sorted(names)}"
    bad = compare(all_paths(model, x, y, compiled), FLOOR)
    assert not bad, f"the compiled fused path differs beyond the noise: {bad}"


def test_bb_at_a_padded_width_trains_on_the_reference(tmp_path, monkeypatch):
    """The BB block runs no padded width: at C = 24, which the surface code pads to 32
    (`fused.PAD`), BB training takes the reference path."""
    monkeypatch.setitem(CASES, "rapids_bb144-C24", 9)
    model, x, y = build("rapids_bb144-C24", tmp_path)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert not fused.applies(model, x)
    assert torch.isfinite(run(model, x, y)["logits"]).all()


def grads_step(model, x, y) -> list[torch.Tensor]:
    """One training forward and backward: [logits, every gradient]; no .grad accumulation."""
    params = [p for p in model.parameters() if p.requires_grad]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x)
    loss = F.binary_cross_entropy_with_logits(logits.float(), y)
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return [logits.detach().float(), *(g for g in grads if g is not None)]


@pytest.mark.parametrize("name", ["rapids_surface_d3", "rapids_color_d3", "rapids_bb144"])
def test_fused_step_replays_under_cuda_graph(name, tmp_path, graph_replay):
    """A CUDA graph of the fused training step replays to the eager step's outputs.

    The capture fails on a host sync or a pageable host copy inside any op of the step. The
    eager step runs twice from one state; the replay must agree with it to within 10 times
    that run-to-run spread (atomic sums may change the order of fp32 adds), plus 1e-6.
    """
    model, x, y = build(name, tmp_path)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    x2 = torch.randint_like(x, 0, model.embedding.num_embeddings)

    def eager():
        model.load_state_dict(state)
        return grads_step(model, x2, y), [b.clone() for b in model.buffers()]

    (out_a, buf_a), (out_b, buf_b) = eager(), eager()
    static_x = x.clone()
    model.load_state_dict(state)
    graph, captured, _ = graph_replay(lambda: grads_step(model, static_x, y), warmup=3)
    model.load_state_dict(state)
    static_x.copy_(x2)
    graph.replay()
    torch.cuda.synchronize()
    pairs = [*zip(captured, out_a, out_b), *zip(model.buffers(), buf_a, buf_b)]
    for i, (got, a, b) in enumerate(pairs):
        if not got.is_floating_point():
            assert torch.equal(got, a), f"tensor {i} differs"
            continue
        spread = rel(b, a)
        assert rel(got, a) <= 10 * spread + 1e-6, f"tensor {i}: {rel(got, a):.3g} vs {spread:.3g}"
