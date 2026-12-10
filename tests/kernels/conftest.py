"""The kernel tests: every test here is in the gpu tier and needs Triton and an sm_80+ GPU.

Without them, each test module skips as a whole before its import, since the kernel modules
import Triton. `graph_replay` captures a training step in a CUDA graph after an eager warmup.
"""

from pathlib import Path

import pytest
import torch
from helpers import kernel_names

from cascade.model.kernels import TRITON

GPU = TRITON and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


class _Skipped(pytest.Module):
    def collect(self):
        pytest.skip("needs Triton and an sm_80+ GPU")


def pytest_pycollect_makemodule(module_path, parent):
    if not GPU:
        return _Skipped.from_parent(parent, path=module_path)
    return None


def pytest_collection_modifyitems(items):
    here = Path(__file__).parent
    for item in items:  # the hook sees every item of the session
        if item.path.is_relative_to(here):
            item.add_marker(pytest.mark.gpu)


@pytest.fixture
def graph_replay():
    """capture(step, warmup) -> (graph, outputs, kernel names): `warmup` eager calls of step()
    on a side stream (compilation, autotuning, kernel builds and cached tables), two profiled
    calls (`kernel_names`), then the capture of one call in a CUDA graph.

    The capture fails on a host sync, a pageable host copy or an autotuning run inside the step.
    The caller copies new inputs into the step's static tensors and replays the graph.
    """

    def capture(step, warmup: int = 2):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(warmup):
                step()
            names = kernel_names(step)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = step()
        return graph, outputs, names

    return capture
