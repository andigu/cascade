"""The forms of a trained decoder: what `eval sweep`, `eval long` and `bench infer` run.

Every form is a `Deployed`: it maps syndrome codes (B, rounds + 1, *grid) to the final-round
logits of the basis logicals (B, len(code.z_basis)), and splits that map into `features` and
`tail` so that `cascade.eval.streaming.Streamer` runs it window by window. `form` builds one:

- `train`: the training module in fp32.
- `bf16`: a copy of the module with its BatchNorms folded (`prepare_for_inference`), under bf16
  autocast. It needs a floating-point decoder with dense maps (`DecoderConfig.foldable`).
- `int`: the bit-exact integer decoder (`QuantizedDecoder`) of a rapids-preset decoder, run by
  `FastDecoder` (the CUDA kernels or the torch.compile path). With `fast=False`, the reference
  `QuantizedDecoder` runs it; both give the same bits, so both carry the name `int`.
- `deployed`: the form that ships: `int` for the rapids preset, `bf16` for a foldable decoder.
"""

import contextlib
import copy
from typing import Protocol

import torch

from cascade.simulate.codes import Code

# Shots per batch when neither the command line nor the recipe's bench.batch_size sets it.
BATCH_SIZE = 4096
FORMS = ("deployed", "train", "bf16", "int")


def batch_size_of(cfg, given: int | None) -> int:
    """`given`, else the recipe's bench.batch_size, else BATCH_SIZE."""
    return given or cfg.get("bench", {}).get("batch_size") or BATCH_SIZE


class Deployed(Protocol):
    """One form of a trained decoder.

    `name` is "train", "bf16" or "int"; `depth` is the trunk depth. `features` maps syndrome
    codes to the tail inputs of each round (B, rounds, ...). `tail` maps the tail inputs of some
    rounds and the GRU state h0 (None: zero) to the logits after the last of them (B, k) and
    the GRU state. Calling the form returns the final-round logits (B, k) of syndrome codes.
    """

    name: str
    depth: int

    def features(self, x: torch.Tensor) -> torch.Tensor: ...

    def tail(
        self, u: torch.Tensor, h0: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def __call__(self, x: torch.Tensor) -> torch.Tensor: ...


class FloatForm:
    """A floating-point `Decoder` on the basis logicals; under autocast to `dtype` if given.
    The logits come out in fp32."""

    def __init__(self, model, code: Code, name: str, dtype: torch.dtype | None = None):
        self.model, self.name, self.dtype = model, name, dtype
        self.depth = model.config.depth
        device = model.embedding.weight.device
        self.basis = torch.tensor(code.z_basis, device=device)

    def _context(self, x: torch.Tensor):
        if self.dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(x.device.type, dtype=self.dtype)

    @torch.no_grad()
    def features(self, x: torch.Tensor) -> torch.Tensor:
        with self._context(x):
            return self.model.features(x)

    @torch.no_grad()
    def tail(self, u, h0=None):
        with self._context(u):
            logits, h = self.model.tail(u, self.model.pool_weight, h0)
        return logits[:, self.basis].float(), h

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        with self._context(x):
            return self.model(x)[:, self.basis].float()


class IntegerForm:
    """The integer decoder, a `QuantizedDecoder` or its `FastDecoder`."""

    name = "int"

    def __init__(self, decoder):
        self.decoder, self.depth = decoder, decoder.depth

    @torch.no_grad()
    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder.features(x)

    @torch.no_grad()
    def tail(self, u, h0=None):
        with torch.autocast(u.device.type, enabled=False):
            logits, h = self.decoder.tail(u, h0=h0)
        return logits[:, -1], h

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)


def form(model, code: Code, which: str = "deployed", *, fast: bool = True) -> Deployed:
    """The form `which` of a trained `Decoder` (see the module docstring). `model` stays the
    training module: `bf16` folds a copy. `int` runs on the model's device; on CUDA its
    `FastDecoder` compiles. Raise ValueError if the decoder has no such form."""
    if which not in FORMS:
        raise ValueError(f"unknown form {which!r}; forms: {', '.join(FORMS)}")
    c = model.config
    if which == "deployed":
        if c.is_preset("rapids"):
            which = "int"
        elif c.foldable:
            which = "bf16"
        else:
            raise ValueError(
                f"the decoder differs from its preset ({', '.join(c.changed())}) and has no "
                "deployed form; use the train form"
            )
    if which == "train":
        return FloatForm(model, code, "train")
    if which == "bf16":
        if not c.foldable:
            raise ValueError("the bf16 form needs a floating-point decoder with dense maps")
        from cascade.model.quant.fold import prepare_for_inference

        folded = copy.deepcopy(model)
        prepare_for_inference(folded)
        return FloatForm(folded, code, "bf16", torch.bfloat16)
    from cascade.model.quant.integer import QuantizedDecoder

    q = QuantizedDecoder.from_qat(model, code)
    if not fast:
        return IntegerForm(q)
    from cascade.model.quant.fast import FastDecoder

    return IntegerForm(FastDecoder(q, compile=q.embedding.device.type == "cuda"))
