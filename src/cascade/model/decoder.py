"""The decoder: embed, trunk of residual blocks, head step, pool over each logical, tail."""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from cascade.model import kernels
from cascade.model.blocks import Features, build_block
from cascade.model.blocks.inverted import StepParams
from cascade.model.presets import DecoderConfig
from cascade.model.quant.qat import ACT_MAX, ActQuant
from cascade.model.stencil import code_stencils
from cascade.model.tail import Tail, TailParams
from cascade.simulate.codes import Code


def embed_table(weight: torch.Tensor, quant: ActQuant) -> tuple[torch.Tensor, torch.Tensor]:
    """(table, codes): the rows of the embedding `weight` on the INT8 grid of `quant`, and their
    INT8 codes. Row 0 (no detector) gets no gradient."""
    table = quant(torch.cat([weight[:1].detach(), weight[1:]]))
    return table, torch.round(table.detach() / quant.scale.detach()).to(torch.int8)


class DecoderParams(NamedTuple):
    """The parameters of a quantized decoder (`Decoder.params`): what the integer export
    (`quant.integer`) and the fused training forward (`kernels.fused`) read.

    trunk holds the `StepParams` of each block's steps; input_index and pool_weight are the
    layout buffers of the decoder.
    """

    embedding: torch.Tensor
    embed_quant: ActQuant
    trunk: list[list[StepParams]]
    head: StepParams
    tail: TailParams
    input_index: torch.Tensor
    pool_weight: torch.Tensor

    def embed_table(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The `embed_table` of the embedding."""
        return embed_table(self.embedding, self.embed_quant)


class Decoder(nn.Module):
    """Map syndrome codes (B, T, *grid) to one logit per logical, (B, K).

    The input is the syndrome grid of `cascade.data.Dataset` over T = rounds + 1 frames, each
    frame of shape `grid` (`cascade.layout`). The head step maps T frames of checks to T - 1
    frames of data qubits, one per round. The tail reads the rounds in order and returns the
    logit after the last one. K is the number of rows of `code.z_logicals`.
    """

    def __init__(self, code: Code, config: DecoderConfig):
        super().__init__()
        self.config = c = config
        st = code_stencils(code)
        self.qat = c.integer
        self.grid = st.layout.shape
        self.embedding = nn.Embedding(st.layout.embed_rows, c.residual_width, padding_idx=0)
        if self.qat:
            self.embed_quant = ActQuant()
        self.trunk = nn.ModuleList(build_block(c, st.trunk, residual=True) for _ in range(c.depth))
        self.head = build_block(c, (st.head,), residual=False)
        self.register_buffer("input_index", torch.from_numpy(st.input_index), persistent=False)
        self.register_buffer("pool_weight", torch.from_numpy(st.pool_weight), persistent=False)
        self.tail = Tail(
            c.residual_width,
            c.gru_hidden,
            c.act,
            lut=self.qat,
            readout_base=c.readout_base,
            gru_input=c.width,
        )
        self.register_buffer("scales_initialized", torch.tensor(not self.qat))

    def embed(self, x: torch.Tensor) -> Features:
        """Embed syndrome codes x (B, T, S). Under QAT the table rounds to its INT8 grid.

        Row 0 (no detector) gets no gradient. While the scales calibrate, the embedding does not
        round and the codes are None.
        """
        w = self.embedding.weight
        q = self.embed_quant if self.qat else None
        if q is None or not q.rounding:
            v = F.embedding(x, torch.cat([w[:1].detach(), w[1:]]))
            return Features(v) if q is None else Features(q(v), q.scale)
        # Each input is one of the table rows, so the quantizer runs on the rows.
        table, codes = embed_table(w, q)
        return Features(F.embedding(x, table), q.scale, codes[x])

    def sites(self, x: torch.Tensor) -> torch.Tensor:
        """The codes (B, T, S) of the trunk sites of syndrome codes x (B, T, *grid).

        Raise unless the frames of x have the shape of the code's input grid.
        """
        if tuple(x.shape[2:]) != self.grid:
            raise ValueError(
                f"the decoder reads frames of shape {self.grid}; this input has frames of shape "
                f"{tuple(x.shape[2:])}"
            )
        return x.flatten(2).long().index_select(2, self.input_index)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Head features (B, T - 1, S, C) of syndrome codes x (B, T, *grid), S head sites.

        The tail pools them into logicals with `pool_weight`.
        """
        h = self.embed(self.sites(x))
        for block in self.trunk:
            h = block(h)
        return self.head(h).values

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (logits := kernels.fused.forward(self, x)) is not None:
            return logits
        return self.tail(self.features(x), self.pool_weight)[0]

    def params(self) -> DecoderParams:
        """The parameters of the quantized decoder; a float decoder has none."""
        if not self.qat:
            raise TypeError("a float decoder has no integer parameters")
        return DecoderParams(
            self.embedding.weight, self.embed_quant, [b.params() for b in self.trunk],
            self.head.params()[0], self.tail.params(), self.input_index, self.pool_weight,
        )  # fmt: skip

    def muon_shapes(self) -> dict[str, tuple[int, int, int]]:
        """Map each Muon parameter name to its (groups, rows, cols) view: a reshape, rows = outputs."""
        shapes = {}
        for prefix, module in [
            *((f"trunk.{i}", b) for i, b in enumerate(self.trunk)),
            ("head", self.head),
            ("tail", self.tail),
        ]:
            shapes |= {f"{prefix}.{k}": v for k, v in module.muon_shapes().items()}
        return shapes

    def optimizer_groups(self) -> dict:
        """Split parameters into "muon", "lion" and "scales" (activation scales, no weight decay).

        "muon" maps each parameter of `muon_shapes` to its (groups, rows, cols) view: the
        matrices of the blocks, the tail's Linear and the GRU. "lion" and "scales" are lists.
        Lion takes the rest: embedding, depthwise kernels, BatchNorm, biases, gamma and the
        readout. Frozen parameters join no group.
        """
        shapes = self.muon_shapes()
        scales = {id(m.log_scale) for m in self.modules() if isinstance(m, ActQuant)}
        muon, lion, scale = {}, [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name in shapes:
                muon[p] = shapes[name]
            else:
                (scale if id(p) in scales else lion).append(p)
        return {"muon": muon, "lion": lion, "scales": scale}

    @torch.no_grad()
    def init_scales(self, x: torch.Tensor) -> None:
        """Set every activation scale from one batch; a decoder without QAT has none.

        The scale maps the 0.9999 quantile of |activation| to 127. The pass runs without
        activation rounding.
        """
        quants = [m for m in self.modules() if isinstance(m, ActQuant)]
        for q in quants:
            q.calibration = []
        try:
            # forward, not __call__: the pass runs eagerly, outside torch.compile, which cannot
            # trace the quantile of a calibration on symbolic shapes.
            self.forward(x)
            for q in quants:
                q.log_scale.copy_(torch.log(q.calibration[0].clamp(min=1e-8) / ACT_MAX))
        finally:
            for q in quants:
                q.calibration = None
        self.scales_initialized.fill_(True)
