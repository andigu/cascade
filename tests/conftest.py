"""The opt-in test tiers: tests marked `cosim` run only when -m names the marker.
Every test starts with the default global torch flags that training changes.
Hypothesis runs a fixed, small set of examples, so every run tests the same inputs.
"""

import pytest
import torch
import torch._dynamo.config
import torch._inductor.config
from hypothesis import settings

settings.register_profile(
    "cascade", derandomize=True, max_examples=50, deadline=None, database=None, print_blob=False
)
settings.load_profile("cascade")

OPT_IN = ("cosim",)


def pytest_collection_modifyitems(config, items):
    for tier in OPT_IN:
        if tier in (config.option.markexpr or ""):
            continue
        off = pytest.mark.skip(reason=f"{tier} tier: pytest -m {tier}")
        for item in items:
            if tier in item.keywords:
                item.add_marker(off)


# The global flags that `cascade.train.run.train` and the Lightning trainer set.
FLAGS = [
    (torch.backends.cuda.matmul, "allow_tf32"),
    (torch.backends.cudnn, "allow_tf32"),
    (torch.backends.cudnn, "deterministic"),
    (torch.backends.cudnn, "benchmark"),
    (torch._dynamo.config, "optimize_ddp"),
    (torch._inductor.config, "coordinate_descent_tuning"),
    (torch._inductor.config, "combo_kernels"),
]


DEFAULTS = (torch.get_float32_matmul_precision(), [getattr(obj, name) for obj, name in FLAGS])


@pytest.fixture(autouse=True)
def restore_torch_flags():
    """Reset the global torch flags to their defaults after each test."""
    yield
    precision, values = DEFAULTS
    torch.set_float32_matmul_precision(precision)
    for (obj, name), value in zip(FLAGS, values):
        setattr(obj, name, value)
