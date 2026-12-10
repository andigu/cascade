"""The graphed training paths against eager training (CUDA).

Run on a GPU node: `pytest -m gpu tests/train`.
"""

import pytest
import torch
from helpers import make_config

from cascade.train import optim
from cascade.train.run import train

muon_kernel = optim.muon_kernel  # None without Triton

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]


def test_graphed_training_matches_eager(tmp_path, standins, monkeypatch):
    """CUDA graphs of the step, the update and the EMA give the eager trajectory. The fused
    kernel runs only under the graph, so both runs take the PyTorch update."""
    monkeypatch.setattr(muon_kernel, "supported", lambda *a: False)
    finals = []
    for graphed in (True, False):
        cfg = make_config(
            "rapids_surface_d3", tmp_path / str(graphed), "train.max_steps=30", "+toy_fixed=true",
            f"train.cuda_graph={graphed}", "ema.start_step=10", "ema.decay=0.9",
        )  # fmt: skip
        module = train(cfg)
        assert module.graphed == graphed
        finals.append(module.model.state_dict())
    for k, v in finals[0].items():
        # Graphs replay the eager kernels; the flat gradient buffer changes no arithmetic.
        torch.testing.assert_close(v, finals[1][k], rtol=1e-6, atol=1e-7, msg=k)


@pytest.mark.parametrize(
    "recipe, overrides",
    [
        ("cascade_surface_d7", ["code.d=3", "decoder.width=8", "decoder.depth=2"]),
        # bf16 autocast, and a width that runs the GRU tail kernels
        (
            "cascade_surface_d7",
            ["code.d=3", "decoder.width=64", "decoder.depth=2", "train.precision=bf16-mixed"],
        ),
        # bf16 autocast at a width that the bn_mlp forward does not tile (not a power of two)
        (
            "cascade_surface_d7",
            ["code.d=3", "decoder.width=48", "decoder.depth=2", "train.precision=bf16-mixed"],
        ),
        ("cascade_bb72", ["decoder.width=8", "decoder.depth=1"]),
        ("rapids_surface_d3", []),
    ],
)
def test_preset_graphed_steps_match_eager(recipe, overrides, tmp_path, monkeypatch):
    """The real decoder of each preset, its blocks and BatchNorm statistics included, takes the
    same steps under the CUDA graphs as eagerly. Both runs see the same sampled batches."""
    monkeypatch.setattr(muon_kernel, "supported", lambda *a: False)
    # The cuDNN Conv3d of the grid stencils picks nondeterministic algorithms unless
    # train.deterministic is set, and Newton-Schulz amplifies their last-bit differences within
    # a few steps.
    steps, finals = 6, []
    for graphed in (True, False):
        cfg = make_config(
            recipe, tmp_path / str(graphed), f"train.max_steps={steps}", "ema.enabled=false",
            f"train.cuda_graph={graphed}", "hardware.benchmark=false", "train.muon_lr=1e-2",
            "train.deterministic=true", *overrides,
        )  # fmt: skip
        module = train(cfg)
        assert module.graphed == graphed
        finals.append(module.model.state_dict())
    for k, v in finals[0].items():
        # With deterministic kernels, the graphs replay the eager arithmetic exactly.
        assert torch.equal(v, finals[1][k]), k
