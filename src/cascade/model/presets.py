"""Decoder configurations and the two presets."""

import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)

# The fields that a preset fixes: they decide which kernels and which inference form run the
# decoder. integer means integer QAT and the bit-exact integer export. readout_base is the GRU
# width at which the muP readout scale readout_base / gru_hidden is 1.
PRESETS = {
    "cascade": {
        "block": "inverted",
        "monarch": False,
        "groups": 1,
        "act": "silu",
        "integer": False,
        "expansion": 2,
        "readout_base": 128,
    },
    "rapids": {
        "block": "inverted",
        "monarch": True,
        "groups": -1,
        "act": "leaky",
        "integer": True,
        "expansion": 2,
        "readout_base": 32,
    },
}
# The GRU state size of each preset; None is the width. A config that sets another size stays on
# its preset, as for the other sizes width, depth and monarch_blocks.
GRU_HIDDEN = {"cascade": None, "rapids": 32}
# The form that integer QAT needs, on the inverted block.
INTEGER = {"block": "inverted", "monarch": True, "groups": -1, "act": "leaky"}
CHOICES = {"block": ("bottleneck", "inverted"), "act": ("silu", "leaky")}
DEPTHWISE = -1  # the `groups` value of a depthwise convolution


@dataclass(frozen=True)
class DecoderConfig:
    """The decoder architecture.

    `preset` fills the fields of `PRESETS` and `gru_hidden` where the config leaves them None.
    `PRESETS` and `GRU_HIDDEN` are the only source of these defaults; the Hydra preset groups set
    only `preset` and the sizes. A value given for a `PRESETS` field that differs from the preset
    makes an experimental configuration. The integer export and the fused rapids training ops
    refuse it; the cascade kernels run wherever they support it.

    - block: "bottleneck" (1x1 down, stencil convolutions at width C, 1x1 up) or
      "inverted" (one step per stencil: stencil convolution at full width, expand, act,
      contract).
    - monarch: the 1x1 maps are Monarch maps (True) or dense (False).
    - groups: the group count of each stencil convolution. 1 is dense; -1 is depthwise, and a
      count equal to the channel count becomes -1.
    - width: the channel count C of each stencil convolution.
    - expansion: the residual width of the bottleneck block is C * expansion, and its 1x1 maps
      run between that width and C. The inverted block has residual width C and expands to
      C * expansion.
    - integer: train with integer QAT (the rapids form) for the bit-exact integer export.
    - monarch_blocks: the block count of each Monarch map; None is balanced.
    - gru_hidden: the GRU state size (default: C for cascade, 32 for rapids). The GRU input
      size is C.
    - readout_base: the GRU width at which the readout scale is 1.
    """

    preset: str
    width: int
    depth: int
    block: str | None = None
    monarch: bool | None = None
    groups: int | None = None
    act: str | None = None
    integer: bool | None = None
    expansion: int | None = None
    monarch_blocks: int | None = None
    gru_hidden: int | None = None
    readout_base: int | None = None

    def __post_init__(self):
        if self.preset not in PRESETS:
            raise ValueError(f"unknown preset {self.preset!r}; valid presets: {', '.join(PRESETS)}")
        for name, value in PRESETS[self.preset].items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)
        if self.gru_hidden is None:
            object.__setattr__(self, "gru_hidden", GRU_HIDDEN[self.preset] or self.width)
        for name, valid in CHOICES.items():
            if getattr(self, name) not in valid:
                raise ValueError(
                    f"unknown {name} {getattr(self, name)!r}; valid values: {', '.join(valid)}"
                )
        if self.expansion < 1:
            raise ValueError(f"expansion {self.expansion} is not a positive integer")
        if self.groups == self.width:
            object.__setattr__(self, "groups", DEPTHWISE)
        if self.groups != DEPTHWISE and (self.groups < 1 or self.width % self.groups):
            raise ValueError(
                f"groups {self.groups} is neither -1 (depthwise) nor a divisor of the "
                f"{self.width} channels of the stencil convolution"
            )
        if self.integer and any(getattr(self, k) != v for k, v in INTEGER.items()):
            raise ValueError(
                f"integer QAT needs {_describe(INTEGER, INTEGER)}; this config has "
                f"{_describe(self, INTEGER)}. Set integer=False to train it in floating point"
            )
        if changed := self.changed():
            log.warning(
                "experimental decoder: %s differ from the %s preset; the integer export and "
                "the fused rapids training ops do not run it",
                _describe(self, changed),
                self.preset,
            )

    @property
    def residual_width(self) -> int:
        """The channel count of the residual stream: the embedding, the block outputs and the
        tail input."""
        return self.width * self.expansion if self.block == "bottleneck" else self.width

    @property
    def foldable(self) -> bool:
        """Whether the inference form folds the BatchNorms (`quant.fold`) and runs under bf16:
        a floating-point decoder with dense maps and dense stencil convolutions."""
        return not self.integer and not self.monarch and self.groups == 1

    @property
    def group_width(self) -> int:
        """The input channels per group of each stencil convolution."""
        return 1 if self.groups == DEPTHWISE else self.width // self.groups

    def changed(self) -> list[str]:
        """Return the preset fields whose values differ from the preset."""
        return [k for k, v in PRESETS[self.preset].items() if getattr(self, k) != v]

    def is_preset(self, preset: str) -> bool:
        """Return whether this config is the preset `preset`: every `PRESETS` field (block,
        monarch, groups, act, integer, expansion, readout_base) equals the preset's. The sizes
        width, depth, gru_hidden and monarch_blocks are free."""
        return self.preset == preset and not self.changed()


def _describe(config, names) -> str:
    get = config.get if isinstance(config, dict) else lambda k: getattr(config, k)
    return ", ".join(f"{k}={get(k)!r}" for k in names)


def require_preset(config: DecoderConfig, preset: str, path: str) -> None:
    """Raise unless `config` is the preset `preset`. Fast kernels and export call this.

    `path` names the caller in the message, for example "the integer export".
    """
    if config.preset != preset:
        raise ValueError(
            f"{path} needs the {preset} preset; this config has preset={config.preset!r}"
        )
    if changed := config.changed():
        raise ValueError(
            f"{path} needs the {preset} preset; this config has {_describe(config, changed)}"
        )
