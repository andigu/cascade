# Quickstart: a decoder for a new code

Cascade stacks residual blocks of stencil convolutions over the code's spacetime, pools features over each logical's support and passes them round by round into a GRU tail that outputs one logit per logical.

## 1. A new code: design the convolution

Belief propagation (BP) passes scalar log-likelihoods between detectors and error mechanisms on the detector error model (DEM) with a fixed local rule. Cascade runs a renormalized BP: it integrates out error nodes and replaces those scalars with `C`-dimensional vectors under a learned update. Each layer runs one message-passing round over one neighborhood, so depth matches BP's iteration count (connecting syndromes and the logical's support across about `d` sites).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bp-dark.svg">
  <img src="assets/bp-light.svg" alt="Left: the detector error model of a distance-5 surface code over rounds t-1, t and t+1, with X and Z detectors and decomposed error edges. Right: Cascade integrates out the error nodes, gives each detector a C-dimensional state and applies one shared learned update over a 3 by 3 window in each of the three rounds.">
</picture>

The check matrices and syndrome circuit determine each detector's stencil regardless of spatial layout: each layer reads the detectors that low-weight errors link to it in the same and neighboring rounds. The stencil need not match the DEM exactly; stacked layers pick up farther couplings.

On a lattice, translation symmetry governs weight sharing and the stencil forms a spatial patch. In lifted or quasi-cyclic codes, such as bivariate bicycle (BB) codes or permutation-matrix codes, cyclic shifts within each block supply the symmetry and the check matrix's nonzero shifts index the stencil.

When boundaries, defects, inhomogeneous noise or the first and last rounds (initialization and final readout) break symmetry locally for sites of the same type, use a shared kernel plus a learned per-position embedding, which acts like local priors in BP. Give sites separate kernels when they play different roles with different BP update rules or have neighborhood shapes that cannot share one stencil; for example, X and Z checks detect different error types and see different neighborhoods, so surface and color codes use separate kernels. Separate weights split the training signal, so start with a shared kernel plus an embedding and split only if accuracy stalls.

See the built-in surface, color and BB stencils as examples.

## 2. Size the model

Start with the repository defaults and adjust depth to match your code:

- `decoder.width`: `64` (`C`, the number of convolution channels)
- `decoder.expansion`: `2`
- `decoder.depth`: roughly `d`, the code distance, so the receptive field covers the code

The GRU tail runs once per logical per round, so codes with many logicals spend most of their time there.

## 3. Make it fast (before training)

Get end-to-end training close to the speed of light: the step time that the GPU's peak compute or memory bandwidth allows. The kernels decide whether training takes hours or weeks: in training, the cascade kernels run about 5 times faster than the PyTorch reference path, and in streaming inference the rapids integer kernels run about 17 times faster. Have your coding agent profile the full training step at the real recipe size (your target model size and `train.shots_per_step`) to optimize data generation, fusions and kernels. Stop once no large gain remains: a ~1.3x speedup justifies new code; a gain under ~10% does not.

Compare step time on real data against a fixed batch; if the fixed batch runs faster, data generation limits step time.

When you scale to multiple GPUs with `hardware.devices` or across nodes, `train.shots_per_step` splits across GPUs with the same math. At each new GPU or node count, measure scaling efficiency (throughput per GPU against the one-GPU run) and profile to fix bottlenecks such as a misconfigured communication backend (for example, NCCL), a slow interconnect or too few data workers per node.

## 4. Train it

Set the target physical error rate in `noise.p`, the stage-1 error rate in `curriculum.start` and the step budget in `train.max_steps`.

- **Error rate and curriculum:** Train at a high `p` where every batch holds at least a few errors (at low `p`, most shots have no errors and carry little signal), then evaluate at lower `p`. Because an untrained model cannot learn at that high `p`, stage 1 starts at a low, nonzero `curriculum.start` where it learns quickly and reaches a modest error (~1%); the exact value barely matters. The curriculum then ramps up to `noise.p`.
- **muP:** The readout scales with the GRU width (`decoder.gru_hidden`; for cascade, `decoder.width`) so learning rates transfer across model sizes. Retune the learning rate only when you change the architecture; a rough retune is enough.
- **WSD schedule:** Training follows a warmup, hold and decay schedule over `train.max_steps`, with decay over the last fraction of steps.
- **Weight decay:** Improves generalization from the training `p` to lower evaluation `p`; `1e-3` to `3e-2` is a reasonable range.

## 5. Scope

The GPU code runs on A100-class GPUs or newer; the PyTorch path runs on any device.

The kernels are optional fast paths. On other hardware, port or drop them and re-profile. Newer GPUs such as sm_90 (H100) run the same code, though they need their own kernels to use new hardware features.
