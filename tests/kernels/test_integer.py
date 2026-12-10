"""The CUDA integer kernels (`FastDecoder`) equal the integer decoder `QuantizedDecoder`, bit for bit.

Each case builds the decoder of one rapids recipe at depth 2, with random BatchNorms, expand
biases and gammas, quantizes it, and runs random syndrome codes through `FastDecoder` on the GPU
and through `QuantizedDecoder.forward_rounds` on the CPU. The cases cover the layout (C, Monarch
blocks) of every rapids recipe and one other layout per code. The integer sums are exact, and the
fp32 tail rounds every operation as the reference does, so every logit has the same bits.
"""

import copy
from pathlib import Path

import pytest
import torch
from helpers import make_config

import cascade
from cascade.builders import build_code

RECIPES = sorted(p.stem for p in (Path(cascade.__file__).parent / "conf/recipe").glob("rapids_*"))
# (recipe, width): a layout of no recipe on each code.
OTHER = [("rapids_surface_d3", 40), ("rapids_color_d3", 48), ("rapids_bb144", 64)]
# (shots, frames): enough shots to split the frames of a shot over several blocks. Two frames
# give the BB half-steps fewer rows per shot than a block holds; the reference path runs them.
SHAPES = [(4, 2), (3, 3), (7, 14), (130, 10)]


@torch.no_grad()
def quantized(code, decoder_cfg):
    """The integer decoder of a seeded random calibrated rapids model (`builders.random_model`)."""
    from cascade.builders import random_model
    from cascade.model.quant.integer import QuantizedDecoder

    sizes = {k: v for k, v in decoder_cfg.items() if k != "preset"}
    model = random_model(code, 0, **sizes)
    return QuantizedDecoder.from_qat(model, code), model.grid, model.embedding.num_embeddings


CASES = [(r, None) for r in RECIPES] + OTHER


@pytest.mark.parametrize(
    "recipe, width", CASES, ids=[r if w is None else f"{r}-C{w}" for r, w in CASES]
)
def test_integer_kernels_match_integer_decoder(recipe, width, tmp_path):
    from cascade.model.quant.fast import FastDecoder

    widths = [] if width is None else [f"decoder.width={width}"]
    cfg = make_config(recipe, tmp_path, "decoder.depth=2", *widths)
    q, grid, rows = quantized(build_code(cfg.code), cfg.decoder)
    fast = FastDecoder(copy.deepcopy(q).cuda(), compile=False)
    assert fast.kernels is not None, "the integer kernels do not run this layout"
    assert fast.kernels.tail is not None, "the tail kernel does not run"
    g = torch.Generator().manual_seed(2)
    bad = {}
    for shots, frames in SHAPES:
        x = torch.randint(0, rows, (shots, frames, *grid), generator=g)
        ref = q.forward_rounds(x)
        out = fast.forward_rounds(x.cuda()).cpu()
        assert out.shape == ref.shape
        n = int((out.contiguous().view(torch.int32) != ref.contiguous().view(torch.int32)).sum())
        if n:
            bad[f"{shots}x{frames}"] = n
    assert not bad, f"logits whose bits differ: {bad}"


@pytest.mark.parametrize("recipe", ["rapids_surface_d3", "rapids_color_d3", "rapids_bb144"])
def test_streamed_kernels_match_whole_shot_integer_decoder(recipe, tmp_path):
    """`FastDecoder` streamed window by window gives the whole-shot logits of `QuantizedDecoder`."""
    from cascade.eval.forms import IntegerForm
    from cascade.eval.streaming import Streamer
    from cascade.model.quant.fast import FastDecoder

    cfg = make_config(recipe, tmp_path, "decoder.depth=2")
    code = build_code(cfg.code)
    q, grid, rows = quantized(code, cfg.decoder)
    fast = FastDecoder(copy.deepcopy(q).cuda(), compile=False)
    assert fast.kernels is not None and fast.kernels.tail is not None
    x = torch.randint(0, rows, (5, 30, *grid), generator=torch.Generator().manual_seed(3))
    whole = q(x)
    for chunk in (1, 4, 100):
        assert torch.equal(Streamer(IntegerForm(fast), code, chunk)(x.cuda()).cpu(), whole), chunk
