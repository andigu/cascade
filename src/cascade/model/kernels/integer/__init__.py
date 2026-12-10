"""The integer decoder of the rapids preset on CUDA, equal to `quant.integer` bit for bit.

`kernels(q)` returns the kernels of the code of a `QuantizedDecoder` q on CUDA: `surface`
(`SurfaceKernels`), `color` (`ColorKernels`) or `bb` (`BBKernels`). It returns None where they
do not run: without Triton, on the CPU, or past the limits that the `supported` function of each
module checks.
"""

from cascade.model.kernels import TRITON

if TRITON:
    from cascade.model.kernels.integer import bb, color, surface


def kernels(q):
    """The integer kernels of q's code, or None where they do not run."""
    if not (TRITON and q.embedding.is_cuda):
        return None
    module, cls = {
        "surface": (surface, surface.SurfaceKernels),
        "color": (color, color.ColorKernels),
        "bb": (bb, bb.BBKernels),
    }[q.kind]
    return cls(q) if module.supported(q) else None
