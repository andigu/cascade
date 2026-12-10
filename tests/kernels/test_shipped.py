"""The shipped cascade decoder, as training dispatches and compiles it, matches its PyTorch
reference and fp64.

The decoder of `cascade_surface_d19` (C = 64, expansion 2) at depth 2 runs one training forward
and backward three times from one state:

- "kernels": `torch.compile` of the decoder under bf16 autocast; the kernels run where their
  package dispatch admits them (the stencil convolution, `bn_mlp` with the post-norm, the GRU);
- "reference": the same decoder with every kernel off (`runtime.available` false), eager, under
  bf16 autocast;
- "fp64": the decoder in float64, which no kernel runs.

The oracle is the fp64 run. The kernels round where the reference rounds, plus twice more: the
convolution reads its input rounded to bf16 (`conv.stencil_conv`), and the residual sum rounds
to the bf16 stream before its BatchNorm (`blocks.inverted`). A bf16 rounding adds a relative
error of at most one unit roundoff u to the value it rounds, and the maps after it carry that
relative error to the outputs and gradients. So for each tensor, with errors relative to the
largest fp64 value,

    err(kernels) <= 2 err(reference) + 2 u,

where the factor 2 covers a different order of the fp32 sums. A running mean is a sum with
cancellation: a relative error u in each value moves the batch mean by up to u times the root
mean square of the values, not u times the mean. Its errors are relative to momentum times the
largest per-channel root mean square of the fp64 batch, from the fp64 running statistics.

A wrong operand, a missed tap or a dropped term gives errors of the size of the values.
"""

import pytest
import torch
import torch.nn.functional as F
from helpers import UNIT_ROUNDOFF, kernel_names, make_config

from cascade.builders import build_code
from cascade.model.decoder import Decoder
from cascade.model.kernels import runtime
from cascade.model.presets import DecoderConfig

BATCH, FRAMES = 16, 6
# The kernels of the dispatched step: the Triton stencil convolution and its weight gradient,
# the bn_mlp forward (Triton) and backward (CUDA), the post-norm (`norm.bn_act`) and the GRU.
LAUNCHED = ("_conv_kernel", "_wgrad_kernel", "_fwd", "bnmlp_bwd", "_stats", "_cell_kernel")


def build(tmp_path):
    cfg = make_config("cascade_surface_d19", tmp_path, "decoder.depth=2")
    torch.manual_seed(0)
    model = Decoder(build_code(cfg.code), DecoderConfig(**cfg.decoder)).cuda().train()
    assert (model.config.width, model.config.expansion) == (64, 2), "not the shipped block"
    with torch.no_grad():
        for n, p in model.named_parameters():
            # BatchNorm affines and gammas away from their initial values, so that a swapped or
            # dropped term shows.
            if n.endswith(("norm.weight", "gamma")):
                p.uniform_(0.5, 1.5)
            if n.endswith("norm.bias"):
                p.uniform_(-0.3, 0.3)
    rows = model.embedding.num_embeddings
    x = torch.randint(0, rows, (BATCH, FRAMES, *model.grid), device="cuda")
    y = torch.randint(0, 2, (BATCH, model.pool_weight.shape[0]), device="cuda").float()
    return model, x, y


def step(model, x, y, bf16: bool):
    """[logits, every parameter gradient] of one training forward and backward."""
    params = list(model.parameters())
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        logits = model(x)
    loss = F.binary_cross_entropy_with_logits(logits.float(), y.to(logits.dtype).float())
    return [logits.detach(), *torch.autograd.grad(loss, params)]


def test_shipped_cascade_decoder_matches_reference_and_fp64(tmp_path, monkeypatch):
    model, x, y = build(tmp_path)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    labels = ["logits", *(f"{n}.grad" for n, _ in model.named_parameters())]
    labels += [n for n, _ in model.named_buffers() if "running" in n]

    def running():
        return [b.clone() for n, b in model.named_buffers() if "running" in n]

    compiled = torch.compile(model)
    names = kernel_names(lambda: step(compiled, x, y, bf16=True))
    missing = [k for k in LAUNCHED if not any(k in n for n in names)]
    assert not missing, f"the step launches no {missing}: {sorted(names)}"
    model.load_state_dict(state)
    kernels = step(compiled, x, y, bf16=True) + running()

    with monkeypatch.context() as m:
        m.setattr(runtime, "available", lambda: False)
        model.load_state_dict(state)
        reference = step(model, x, y, bf16=True) + running()
        model.double().load_state_dict(state)
        fp64 = step(model, x, y, bf16=False) + running()

    u = UNIT_ROUNDOFF[torch.bfloat16]
    oracle = dict(zip(labels, fp64, strict=True))
    bad = {}
    for label, k, r, o in zip(labels, kernels, reference, fp64, strict=True):
        scale = o.abs().max().item()
        if label.endswith("running_mean"):
            mom = model.trunk[0].steps[0].norm.momentum
            # One step from mean 0 and variance 1: running = mom * batch + (1 - mom) * initial.
            var = (oracle[label.replace("mean", "var")] - (1 - mom)) / mom
            scale = mom * ((o / mom) ** 2 + var).sqrt().max().item()
        err_k = (k.double() - o).abs().max().item() / scale
        err_r = (r.double() - o).abs().max().item() / scale
        if err_k > 2 * err_r + 2 * u:
            bad[label] = (f"{err_k:.3g}", f"{err_r:.3g}")
    assert not bad, f"(kernels, reference) error beyond the bound: {bad}"


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()
