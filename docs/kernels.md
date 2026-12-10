# GPU kernels

`cascade.model` holds the PyTorch reference for every kernel and runs on any device. Kernels in [src/cascade/model/kernels/](../src/cascade/model/kernels/) run only when they support the preset, shape and GPU. Otherwise the reference runs. The kernels target A100-class GPUs or newer, and tests run on the A100.

## Two kernel families

The cascade and rapids presets use separate kernel families. They share only the Muon update.

- The cascade kernels are float primitives. The blocks and tail call them one by one: stencil convolution, pointwise step, BatchNorm and tail GRU.
- The rapids kernels run the full training forward pass of `Decoder` as one op (`fused.forward`) on their own convolution and pointwise kernels. The rapids family also includes the table GRU and the bit-exact integer decoder behind `FastDecoder`.

| Path | Preset | Code | Used by |
|---|---|---|---|
| Stencil convolution (`conv.stencil_conv`) | cascade | all | dense stencil convolutions of both block types on CUDA, in training and evaluation |
| Pointwise step (`pointwise.bn_mlp`) | cascade | all | BatchNorm, 1x1 maps, SiLU, residual and post-add BatchNorm of the inverted step with dense maps, in bf16 training on CUDA; fp32 uses the reference |
| BatchNorm (`norm`) | cascade | all | each training-mode BatchNorm of the bottleneck block on CUDA, fused with SiLU or the residual |
| Tail GRU (`tail.last_state`) | cascade | all | `Tail.forward` on CUDA with pool weights and no h0, in training and evaluation |
| Fused training step (`fused`) | rapids | surface, color, BB | `Decoder.forward` in training under bf16 autocast |
| Table GRU (`tail.gru_scan`) | rapids | surface, color | quantized tail GRU on CUDA in fp32, hidden size 32 |
| Integer decoder (`integer`) | rapids | surface, color, BB | `FastDecoder`: the `int` form of `eval` and `bench infer` |
| Muon update (`optim.muon`) | both | all | the optimizer, under CUDA graphs or with fixed gradients, for contiguous fp32 CUDA parameters |

Kernels select on each stencil's lattice (`Stencil.geometry`: the surface grid, the BB torus or the color tiles). A stencil without a geometry runs on the reference.

## Limits

Each kernel requires a GPU of compute capability 8.0 or newer with enough shared memory for the kernel.

- Stencil convolution: dense convolutions in fp32 or bf16. Where it does not run, a dense bottleneck convolution on the surface grid runs on cuDNN `Conv3d`, and every other convolution runs on the reference.
- Pointwise step: bf16 only, training-mode BatchNorms, SiLU and dense maps without bias. C must be 16, 32 or 64, and `expansion` x C must be a multiple of 16 up to 128. Other widths use the reference.
- BatchNorm: training-mode `BatchNorm1d` in fp32 or bf16, with SiLU or no activation.
- Tail GRU: exact gates in fp32 or bf16, with input and state sizes as multiples of 64.
- Fused training step: the unchanged rapids preset (`config.is_preset("rapids")`) in training under bf16 autocast, without a down map in the tail. The trunk width C must be 16, 32, 40, 48, 64, 72 or 128, and the code must accept it: 16, 32, 48 or 64 on the surface code, a multiple of 8 on the color code and a multiple of 32 on BB codes. Surface and color codes also run C = 24 on the C = 32 kernels with zero-padded channels.
- Integer decoder: BB inputs shorter than a block of rows per shot (two frames at depth 1) run on `QuantizedDecoder`. Without the integer kernels (on CPU or an unsupported layout), `FastDecoder` runs its PyTorch integer path, which `torch.compile` compiles on CUDA.

The cascade kernels run any form they support, so a cascade config with `block` `bottleneck` keeps its kernels.

## Numerics

Under bf16 autocast, the residual stream between blocks is bf16. The bottleneck block sums the residual in fp32. The pointwise step rounds the sum to bf16 before the post-add BatchNorm. It also recomputes the expanded activation during the backward pass instead of storing it.

## Block choice and step time

The cascade preset uses the inverted block because its residual stream has width C instead of C * `expansion`. At `expansion` 2 both blocks use the same FLOPs per step, so the difference is the bytes a step moves. On one A100-40GB with the cascade kernels, at 128 shots per GPU, cascade_surface_d19 trains in 148 ms and 7.2 GiB per step with the inverted block, against 224 ms and 19.1 GiB with the bottleneck block (1.51x faster, 2.6x less memory).

## Code layout

Packages group kernels by primitive: `conv`, `pointwise`, `norm`, `tail`, `fused`, `integer` and `optim`. Code outside `kernels` calls only the entry functions in the table above. Each entry takes the PyTorch reference arguments and runs its kernel, or returns `None` when the kernel cannot run: without Triton (`kernels.TRITON`), on CPU, when `runtime.available()` is false, or outside the kernel's limits. On `None`, the caller runs the reference:

```python
out = kernels.pointwise.bn_mlp(dw, norm, expand, bias, contract, act, gamma, skip, post_norm, dtype)
if out is None:
    out = ...  # the PyTorch reference
```

`fused.forward` reads weights only through `Decoder.params()`, which integer export (`IntegerConstants.from_qat`) also reads.

The Muon update is the one exception. `cascade.train.optim` checks `optim.muon.supported` per parameter and splits each group into parameters the fused kernel updates and the rest. Because the split depends on optimizer state (fixed gradient addresses or a CUDA graph), it stays in the optimizer.

The CUDA kernels compile with NVRTC on first use for the device and need no nvcc. NVRTC loads from the NVIDIA wheels PyTorch installs, else from the system library. `runtime.available()` returns true on a device of compute capability 8.0 or newer where NVRTC and the driver library load.

## Tests

[tests/kernels/](../tests/kernels/) contains one test file per primitive (`test_conv.py`, `test_pointwise.py`, `test_norm.py`, `test_tail.py`, `test_integer.py`, `test_optim.py`). It also includes `test_fused.py` for the eager and compiled rapids step, `test_shipped.py` for the shipped cascade decoder under training dispatch and compilation, and `test_runtime.py` for fallback checks under lower shared memory or compute capability. Each test verifies kernels against the PyTorch reference in fp64 and checks the integer path bit for bit. Patching `runtime.available()` to return `False` runs the reference everywhere. These `gpu`-tier tests skip without Triton and an A100-class GPU or newer. Run them on a GPU node with `uv run pytest -m gpu tests/kernels tests/train`.
