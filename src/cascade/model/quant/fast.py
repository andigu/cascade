"""Fast forward pass of a `QuantizedDecoder`, bitwise equal to its reference.

On CUDA the integer kernels of `kernels.integer` run where they handle the layout:
- surface: one kernel per trunk step, the last one with the head and the pool
  (`surface.SurfaceKernels`);
- color: one kernel per trunk step and one for the head and the pool (`color.ColorKernels`);
- BB: one kernel per half-step and one for the head (`bb.BBKernels`), then the pool in
  torch.
The fp32 tail then runs as one more kernel where it applies. `features` and `tail` split the
forward pass as those of `QuantizedDecoder` do, so `eval.streaming.Streamer` runs the kernels
window by window.

Elsewhere (the CPU, a host without Triton, or a layout that the kernels refuse) torch.compile runs
the path below. The integer datapath sums its products in fp32. Every input, weight and partial
sum is an integer below 2**24 in magnitude (see `QuantizedDecoder.accumulator_bounds`), so each
fp32 sum is exact in any order. The requants run in int64, as in the reference.

- The depthwise sums run in fp32, one gather per stencil tap.
- Each Monarch map runs as one dense integer matrix, the product of its two factors. On CUDA
  the matmul reads fp16 inputs and sums in fp32 on the tensor cores; fp16 holds every integer
  up to 2048 exactly.
- The fp32 tail is `QuantizedDecoder.tail`. Under torch.compile its Triton kernels round every
  multiply and every add on its own: the constructor turns off Triton's fusion of a multiply
  and an add into one FMA, for every Triton kernel that compiles after it. Inductor keeps the
  order of the explicit sums (the surface and color pairwise trees, the BB chains).

TF32 must be off: TF32 rounds the fp32 inputs of a matmul.
"""

import torch
from torch import nn

from cascade.model.kernels import integer
from cascade.model.quant.integer import (
    QuantizedDecoder,
    depthwise,
    expand_requant,
    requant,
)

# fp16 holds every integer of magnitude up to 2**11 exactly.
FP16_EXACT = 1 << 11


@torch.library.custom_op("cascade::mm_fp32_out", mutates_args=())
def _mm_fp32_out(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """fp16 matmul with fp32 sums and an fp32 result, as one op that torch.compile can trace."""
    return torch.mm(x, w, out_dtype=torch.float32)


@_mm_fp32_out.register_fake
def _(x, w):
    return x.new_empty((x.shape[0], w.shape[1]), dtype=torch.float32)


def _matmul(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Exact product of integer-valued x (..., n) and w (n, m) as fp32."""
    if not x.is_cuda:
        return x.to(torch.float32) @ w
    x2 = x.reshape(-1, x.shape[-1]).to(torch.float16)
    return _mm_fp32_out(x2, w.to(torch.float16)).view(*x.shape[:-1], w.shape[1])


class FastDecoder(nn.Module):
    """Fast forward pass of a `QuantizedDecoder`; see the module docstring.

    `kernels` holds the integer kernels that run, or None on the torch.compile path.
    """

    def __init__(self, qmodel: QuantizedDecoder, compile: bool = True):
        super().__init__()
        self.q = qmodel
        self.kernels = integer.kernels(qmodel)
        self.integer, self.ref_tail = self._integer, qmodel.tail
        if self.kernels is None:
            self._compile_path()
        compile_tail = self.kernels is None or self.kernels.tail is None
        if compile and compile_tail:
            try:
                import triton

                triton.knobs.language.default_fp_fusion = False
            except ImportError:
                pass
            if self.kernels is None:
                self.integer = torch.compile(self._integer, dynamic=False)
            self.ref_tail = torch.compile(qmodel.tail, dynamic=False)

    def _compile_path(self):
        """The dense Monarch matrices and depthwise weights of the torch.compile path."""
        qmodel = self.q
        self.steps = [*qmodel.steps, qmodel.head]
        monarch = [(s.expand.dense(), s.contract.dense()) for s in self.steps]
        worst = max(w.abs().max().item() for pair in monarch for w in pair)
        assert worst <= FP16_EXACT, f"a Monarch weight of {worst} has no exact fp16 value"
        self.monarch = [(e.float(), c.float()) for e, c in monarch]
        # dw[i]: (C, S_out, kt, k), selected by target type.
        self.dw = [s.dw_w[:, s.target_type].float() for s in self.steps]
        self.embedding = qmodel.embedding.to(torch.int8)

    def _step(self, h: torch.Tensor, i: int, skip: torch.Tensor | None) -> torch.Tensor:
        s = self.steps[i]
        expand, contract = self.monarch[i]
        dw = depthwise(h.float(), self.dw[i], s.stencil, s.neighbors)
        z = requant(dw.to(torch.int64), s.dw_rq)
        e = _matmul(z, expand).to(torch.int64) + s.expand.bias
        e = expand_requant(e, s.expand.rq)
        m = _matmul(e, contract).to(torch.int64) + s.contract.bias
        if s.residual:
            return s.post(skip.to(torch.int64), m).to(torch.int8)
        return requant(m, s.contract.rq).to(torch.int8)

    def _integer(self, x: torch.Tensor) -> torch.Tensor:
        """Integer pool sums (B, T-1, k, C) as int64 of the syndrome grid x."""
        h = self.embedding[self.q.sites(x)]
        n = self.q.steps_per_block
        for i in range(0, len(self.q.steps), n):
            skip = h
            for j in range(i, i + n):
                h = self._step(h, j, skip if self.steps[j].residual else None)
        u = self._step(h, len(self.q.steps), None)
        return u[:, :, self.q.pool_idx].to(torch.int64).sum(3)

    @torch.no_grad()
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Integer pool sums (B, T-1, k, C) in int64 of the syndrome grid x, as
        `QuantizedDecoder.features`."""
        assert not torch.backends.cuda.matmul.allow_tf32, "TF32 changes the fp32 sums"
        k = self.kernels
        if k is None:
            return self.integer(x)
        if self.q.kind == "bb" and not k.handles(x.shape[1]):
            return self.q.features(x)
        sites = self.q.sites(x).to(torch.int32)
        if self.q.kind == "bb":
            return k.head_output(sites)[:, :, self.q.pool_idx].to(torch.int64).sum(3)
        return k.pooled(sites)[:, :, None].to(torch.int64)

    @torch.no_grad()
    def tail(
        self, pooled: torch.Tensor, h0: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The tail of `QuantizedDecoder.tail` on pool sums (B, T, k, C): logits (B, T, k) and the
        final GRU state (B k, n), from h0 (zero by default). The tail kernel runs where it applies."""
        k = self.kernels.tail if self.kernels is not None else None
        if k is None:
            with torch.autocast(device_type=pooled.device.type, enabled=False):
                return self.ref_tail(pooled, h0=h0)
        if self.q.kind == "bb":
            return k(pooled.int(), h0)
        logits, h = k(pooled[:, :, 0].int(), h0)
        return logits[..., None], h

    @torch.no_grad()
    def forward_rounds(self, x: torch.Tensor) -> torch.Tensor:
        return self.tail(self.features(x))[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_rounds(x)[:, -1]

    @property
    def depth(self) -> int:
        return self.q.depth
