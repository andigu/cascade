"""Windowed streaming gives the logits of the whole-shot decoder."""

import pytest
import torch
from helpers import CODES

from cascade.eval.forms import FloatForm, IntegerForm
from cascade.eval.streaming import Streamer
from cascade.model.quant.fast import FastDecoder
from cascade.model.quant.integer import QuantizedDecoder
from cascade.simulate.codes import SurfaceCode

# Windows of 1 round, a few windows with a short last one, and one window longer than the shot.
CHUNKS = [1, 4, 100]


@pytest.mark.parametrize("code", CODES.values(), ids=lambda c: c.name)
def test_rapids_streaming_is_bit_exact(code, random_decoder, syndromes):
    """The integer decoder and its `FastDecoder` give the same pool sums and logits streamed as
    the integer decoder on the whole shot. On the CPU the `FastDecoder` runs its torch path; the
    GPU tier streams the kernels (`tests/kernels/test_integer.py`)."""
    q = QuantizedDecoder.from_qat(random_decoder("rapids", code, depth=3), code)
    x = syndromes(code, 17, 3)
    whole, features = q(x), q.features(x)
    for decoder in (q, FastDecoder(q, compile=False)):
        for chunk in CHUNKS:
            stream = Streamer(IntegerForm(decoder), code, chunk)
            assert torch.equal(torch.cat(list(stream.windows(x)), 1), features), chunk
            assert torch.equal(stream(x), whole), chunk


def test_cascade_streaming_matches_to_float_rounding(random_decoder, syndromes):
    code = SurfaceCode(3)
    model = random_decoder("cascade", code, depth=3)
    x = syndromes(code, 17, 3)
    whole = model(x)[:, list(code.z_basis)]
    # cuDNN and CPU convolutions sum in an order that depends on the frame count, so a window
    # and the whole shot differ by fp32 rounding: a few ulp of 2^-23 on logits of order 1,
    # grown by the trunk depth. The tolerance is about 100 ulp.
    tol = 100 * 2.0**-23 * max(1.0, whole.abs().max().item())
    for chunk in CHUNKS:
        streamed = Streamer(FloatForm(model, code, "train"), code, chunk)(x)
        assert streamed.shape == whole.shape
        assert (streamed - whole).abs().max().item() <= tol, chunk
