"""Code families: each kind of code, registered once.

`FAMILIES` maps a family name, the `code.family` of a training config, to its `Family`. The
config, the decoder, the evaluation tasks and the integer export look a code up here. A new
code needs a `Code` class, a stencil builder and an entry here (docs/architecture.md, "Add
your own code").
"""

from collections.abc import Callable
from dataclasses import dataclass

from cascade.model.stencil import CodeStencils, bb_stencils, color_stencils, surface_stencils
from cascade.simulate.codes import BB_CODES, BivariateBicycle, Code, ColorCode, SurfaceCode


@dataclass(frozen=True)
class Family:
    """What the package needs to know about one family of codes.

    - code_type: the class of its codes. `family_of` finds the family of a code by its class.
    - build: the code of a `code` config group, which holds `d` and `name`.
    - stencils: the trunk and head stencils of a code (`cascade.model.stencil`).
    - rounds_per_d: a memory experiment without `circuit.rounds` runs rounds_per_d * d rounds.
    - decompose: the sinter tasks decompose the DEM into graph-like errors, as matching needs.
    - design: the integer export and FPGA design of the family, or None without one.
    """

    code_type: type
    build: Callable[..., Code]
    stencils: Callable[[Code], CodeStencils]
    rounds_per_d: int = 1
    decompose: bool = False
    design: str | None = None


FAMILIES: dict[str, Family] = {
    "surface": Family(
        SurfaceCode, lambda c: SurfaceCode(c.d), surface_stencils, decompose=True, design="surface"
    ),
    "color": Family(
        ColorCode, lambda c: ColorCode(c.d), color_stencils, rounds_per_d=3, design="color"
    ),
    "bb": Family(BivariateBicycle, lambda c: BB_CODES[c.name], bb_stencils, design="bb"),
}


def family_of(code: Code) -> Family:
    """The family of `code`: the entry of its class, else of its nearest base class."""
    for cls in type(code).__mro__:
        for family in FAMILIES.values():
            if family.code_type is cls:
                return family
    raise ValueError(f"no code family is registered for {type(code).__name__} ({code.name})")
