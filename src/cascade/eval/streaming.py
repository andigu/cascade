"""The decoder on long shots, one window of rounds at a time.

The trunk and head read a bounded window of frames, and the GRU state of the tail carries the
rest. `Streamer` runs the trunk on windows of `chunk` rounds plus the receptive field and runs
the tail with the GRU state carried from window to window. A 10,000-round shot never sits in the
trunk at once.

The streamed logits of the integer form equal its whole-shot logits bit for bit: the trunk sums
integers exactly, and the tail adds in a fixed order for every row. The floating-point forms sum
their matmuls and convolutions in an order that depends on the frame count, so their streamed
logits equal the whole-shot logits only to the rounding of their dtype.
"""

import torch

from cascade.eval.forms import Deployed
from cascade.model.stencil import code_stencils
from cascade.simulate.codes import Code


def receptive_field(code: Code, depth: int) -> tuple[int, int]:
    """Return (past, future): the logit of round t reads frames t - past to t + future."""
    st = code_stencils(code)
    steps = [*st.trunk * depth, st.head]
    return sum(s.pad for s in steps), sum(s.time_taps - 1 - s.pad for s in steps)


class Streamer:
    """Final-round logits of a form of a decoder (`cascade.eval.forms`), one window of rounds at
    a time.

    Round t reads frames t - past to t + future, so a window of W = chunk + past + future frames
    gives the features of its inner rounds as the whole shot gives them. The stream's own ends
    read zero frames, as in the whole-shot decoder. A streamer is a form of the same name.
    """

    def __init__(self, form: Deployed, code: Code, chunk: int):
        if chunk < 1:
            raise ValueError("chunk must be at least 1")
        self.form, self.chunk, self.name = form, chunk, form.name
        self.past, self.future = receptive_field(code, form.depth)

    @torch.no_grad()
    def windows(self, x: torch.Tensor):
        """Yield the tail inputs (`Deployed.features`) of the rounds of each window, in stream
        order.

        x: syndrome codes (B, T, *grid), T = rounds + 1.
        """
        t = x.shape[1]
        rounds, w = t - 1, self.chunk + self.past + self.future
        start, emitted = 0, 0
        while emitted < rounds:
            end = min(start + w, t)
            hi = rounds if end == t else end - self.future
            yield self.form.features(x[:, start:end])[:, emitted - start : hi - start]
            emitted, start = hi, hi - self.past

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Return the final-round logits (B, k), carrying the GRU state from window to window."""
        h = None
        for u in self.windows(x):
            logits, h = self.form.tail(u, h)
        return logits
