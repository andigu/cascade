"""The kernels respect the device limits that `runtime` reports.

Each case runs one training step (forward, backward and a Muon update) of a recipe at depth 2,
with the device reporting other limits than the A100's. A spy records every CUDA C++ kernel that
the step builds, with its shared memory, and every Triton launch.
"""

import ctypes

import pytest
import torch
import triton
from helpers import make_config

from cascade.builders import build_model, make_dataset
from cascade.model.kernels import runtime
from cascade.train.optim import Muon

# Opt-in shared memory per block of sm_86 and sm_89 GPUs (RTX 30 and 40, A10, A40, L4, L40).
SMEM_99K = 99 * 1024
# CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: the static shared memory of a function.
STATIC_SMEM = 1


@pytest.fixture
def launches(monkeypatch):
    """The CUDA C++ kernels that the test builds, as (name, dynamic + static shared memory), and
    the names of its Triton launches."""
    built, triton_runs = [], []
    function, run = runtime.function, triton.runtime.jit.JITFunction.run

    def spy_function(device, name, defines, src, smem=0):
        fn = function(device, name, defines, src, smem)
        static = ctypes.c_int()
        runtime._load()[1].cuFuncGetAttribute(ctypes.byref(static), STATIC_SMEM, fn)
        built.append((name, smem + static.value))
        return fn

    def spy_run(self, *args, **kwargs):
        triton_runs.append(self.fn.__name__)
        return run(self, *args, **kwargs)

    monkeypatch.setattr(runtime, "function", spy_function)
    monkeypatch.setattr(triton.runtime.jit.JITFunction, "run", spy_run)
    return built, triton_runs


def train_step(name: str, tmp_path) -> None:
    """One forward, backward and Muon update of recipe `name` (with "+key=value" overrides) at
    depth 2 under bf16 autocast."""
    recipe, *overrides = name.split("+")
    cfg = make_config(recipe, tmp_path, "decoder.depth=2", *overrides)
    torch.manual_seed(0)
    model = build_model(cfg).cuda().train()
    x = next(iter(make_dataset(cfg)(batch_size=16, p=cfg.noise.p, seed=0)))[0]
    x = torch.from_numpy(x).cuda().long()
    model.init_scales(x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x)
    out.float().sum().backward()
    Muon.from_config(model, cfg.train, cuda_graph=True).step()
    torch.cuda.synchronize()


# The default cascade preset (bn_mlp backward: 144 KB), the bottleneck block, and rapids widths
# whose row kernels need more than 99 KB (C = 72, 128) or less (bb144, C = 32).
CASES = ["cascade_surface_d7", "cascade_surface_d7+decoder.block=bottleneck", "rapids_color_d11",
         "rapids_color_d15", "rapids_bb144"]  # fmt: skip


@pytest.mark.parametrize("name", CASES)
def test_no_launch_exceeds_the_shared_memory_of_the_device(name, tmp_path, monkeypatch, launches):
    """With 99 KB of shared memory per block, every kernel that needs more falls back to the
    PyTorch path, and the kernels that fit still run."""
    monkeypatch.setattr(runtime, "_smem_limit", lambda index: SMEM_99K)
    train_step(name, tmp_path)
    built, triton_runs = launches
    assert built or triton_runs, "no kernel ran"
    assert all(smem <= SMEM_99K for _, smem in built), built


@pytest.mark.parametrize("name", CASES)
def test_no_kernel_runs_below_compute_capability_8(name, tmp_path, monkeypatch, launches):
    """On a device of compute capability 7.5, every step falls back to the PyTorch path."""
    monkeypatch.setattr(runtime, "_capability", lambda index: (7, 5))
    train_step(name, tmp_path)
    assert launches == ([], [])
