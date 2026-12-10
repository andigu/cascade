# Decoder architecture

`Decoder` ([src/cascade/model/decoder.py](../src/cascade/model/decoder.py)) decodes rotated surface, triangular 6.6.6 color and bivariate-bicycle (BB) codes. `DecoderConfig` ([src/cascade/model/presets.py](../src/cascade/model/presets.py)) configures its shape and preset.

- [integer_spec.md](integer_spec.md): integer export of the rapids preset.
- [kernels.md](kernels.md): GPU kernels.
- [fpga.md](fpga.md): FPGA decoders.

## Dataflow

```
syndrome codes (B, T, *grid)
  -> embed       one C-channel vector per site
  -> trunk       depth x block over the code's stencils, shared residual
  -> head        one step onto the data qubits of the logicals
  -> pool        sum / sqrt(weight) over each logical's support
  -> tail        Linear + act per round, GRU, readout of the final state
  -> logits (B, K)
```

The input has T = rounds + 1 frames. The head maps T check frames to T - 1 data-qubit frames, one per round. K is the row count of `code.z_logicals`, giving one logit per logical.

## Input and embedding

Each frame holds one code per cell of the input grid ([src/cascade/layout.py](../src/cascade/layout.py)):

| Code | Meaning |
|--|--|
| 0 | No check at this cell, or no detector in this round |
| 1 | No detection event |
| 2 | Detection event |

A color tile holds an X check (x) and a Z check (z) as 3x + z (9 values). `Decoder.sites` gathers trunk sites from the grid (`input_index`). `Decoder.embed` maps each code to a C-channel vector via `nn.Embedding`; row 0 gets no gradient.

## Stencils

A stencil lists the input sites each output site reads ([src/cascade/model/stencil.py](../src/cascade/model/stencil.py)). Output site s in frame t reads `neighbors[s, k]` in frame t + kt - pad for each spatial tap k and time tap kt. Neighbor -1 and out-of-range frames read zero. Each output site has a target type with its own kernel.

| Code | Stencil | Taps k | Target types | Time taps | pad |
|--|--|--|--|--|--|
| surface | trunk | 3 x 3 window, k = 3 ky + kx | X / Z site (checkerboard) | 3 | 1 |
| surface | head | 2 x 2 checks of a data qubit, k = 2 ky + kx | data-qubit parity | 2 | 0 |
| BB | check to data | the 6 checks of a data qubit | L / R data | 2 | 0 |
| BB | data to check | the 6 data qubits of a check | X / Z check | 2 | 1 |
| color | trunk | the tile and its 6 neighbor tiles | one type | 3 | 1 |
| color | head | the 3 tiles of a data qubit | sublattice | 2 | 0 |

T input frames give T + 2 pad - time_taps + 1 output frames. Trunk sites are every cell of the (d + 1) x (d + 1) check grid (surface), checks in code order (BB) or tiles (color). Head sites are data qubits in the support of any logical. BB taps follow code term order: tap k < 3 of an X check reads its L data qubit via A_{k+1} and tap k >= 3 reads its R data qubit via B_{k-2}.

`stencil_conv` is the PyTorch reference for every stencil convolution, depthwise or dense. Each stencil also carries its site lattice in `geometry`: `Grid(h, w)` (surface trunk), `Torus(l, m)` (BB) or `Hex(d)` (color trunk). The code's stencil builder sets it.

## Blocks

Both block types ([src/cascade/model/blocks/](../src/cascade/model/blocks/)) share one residual form:

    x' = BN(x + gamma * f(x))

f is the main path, gamma is a learned per-channel scale (initial value 0.1) and BN is BatchNorm on the sum. The block types differ only in f. Without a residual, a block returns f(x).

On surface and color codes (one trunk stencil), f runs one stencil convolution. On BB codes, f runs check-to-data then data-to-check and adds the residual on the checks.

### Block knobs

`DecoderConfig` configures blocks with:

- `block`: `bottleneck` or `inverted`. Sets where the stencil convolution sits and how the block steps through stencils.
- `monarch`: Monarch (True) or dense (False) 1x1 maps.
- `groups`: group count of each stencil convolution. 1 is dense, -1 or the channel count is depthwise (one group per channel) and any other divisor of the channel count runs on the PyTorch reference path.
- `width`: channel count C of each stencil convolution. `expansion` sets the other width: residual width C * `expansion` for `bottleneck`, or expanded width C * `expansion` (residual width C) for `inverted`.

Every stencil convolution weight has shape (types, C, time_taps, taps, g), where g = C / groups is the input channel count per group. Muon trains each group's (g, time_taps * taps * g) matrix; Lion trains depthwise weights.

A Monarch map multiplies two block-diagonal factors with a fixed channel shuffle between them. `monarch_blocks` sets the block count nb. With mid as the map's smaller width, None selects the largest divisor of mid at most sqrt(mid). Every output reads every input when mid / nb >= nb.

### Bottleneck

`Bottleneck` ([bottleneck.py](../src/cascade/model/blocks/bottleneck.py)) maps residual width C * `expansion` down to C, runs each stencil convolution at C and maps back up:

    f(x) = up(act(BN(conv_n(... act(BN(conv_1(act(BN(down(x))))))))))

`down` and `up` have no bias.

### Inverted

`Inverted` ([inverted.py](../src/cascade/model/blocks/inverted.py)) runs one `Step` per stencil and applies the residual on the last `Step`. Each `Step` applies:

1. Stencil convolution at full width C.
2. BatchNorm.
3. Expand map: C to `expansion` x C channels plus a learned bias.
4. Activation.
5. Contract map: back to C channels; on a residual `Step`, gamma multiplies its rows.

[kernels.md](kernels.md) lists the GPU kernels that run these blocks and their limits.

## Head and pool

The head is a residual-free block over the head stencil that produces (B, T - 1, sites, C). On BB codes, the head stencil restricts the check-to-data stencil to head sites.

The pool sums the head output over each logical's support and divides by sqrt(weight) (`pool_weight`).

## Tail

`Tail` ([src/cascade/model/tail.py](../src/cascade/model/tail.py)) runs once per logical and shares weights across logicals. Under autocast, its products use the autocast dtype (bf16 in cascade training), while the rapids table GRU keeps its weight dtype, fp32. Steps:

1. Pre: per-round `Linear(R, R)` on residual width R followed by the activation. It applies the weight to each site's head output, pools and adds the bias.
2. Down: on `bottleneck` (R = C * `expansion` > C), a bias-free `Linear(R, C)` maps the activated pool sums to C. `inverted` has R = C and omits this layer.
3. `GRU` with input size C and state size `gru_hidden` (default C). State starts at zero or at a given h0 to carry state across stream windows. Float modes use exact sigmoid and tanh; integer QAT uses the integer datapath lookup tables forward and exact-function gradients backward.
4. Readout: `Linear(hidden, 1)` on the final state gives the logit.

Readout multiplies its input by base / hidden (the muP output multiplier), where base is the scale-1 GRU width (`readout_base`, listed in Presets). Weight and bias initialize to their default draw times sqrt(hidden / base). `Tail.readout_weight()` folds this scale into the weight for integer export.

## Time context

Each surface or color trunk step reads rounds t - 1, t and t + 1; each BB block reads one past and one future round across its two convolutions. The head reads rounds t and t + 1. A decoder of depth L sees L + 1 rounds of future context per round, so each layer adds one round of decision latency.

## Presets

`PRESETS` in `presets.py` fixes the fields that determine which kernels and inference form can run a decoder. It is the only source of their values: a field left None in `DecoderConfig`, or null in the Hydra config, takes the preset value. The preset groups in [src/cascade/conf/preset/](../src/cascade/conf/preset/) set only the preset and its default width and depth; the recipes set sizes.

| Field | `cascade` | `rapids` |
|--|--|--|
| `block` | `inverted` | `inverted` |
| `monarch` | False (dense) | True |
| `groups` | 1 (dense) | -1 (depthwise) |
| `act` | `silu` | `leaky` (leaky ReLU, slope 1/8) |
| `integer` | False: float training; the inference form folds the BatchNorms (`quant.fold`) | True: integer QAT and bit-exact integer export |
| `expansion` | 2 | 2 |
| `readout_base` | 128 | 32 |
| default sizes | width 64, depth 4, `gru_hidden` C | width 64, depth 9, `gru_hidden` 32 |

Overriding any `PRESETS` field (`block`, `monarch`, `groups`, `act`, `integer`, `expansion`, `readout_base`) marks a config experimental and logs a warning. Changing only sizes (width, depth, `gru_hidden`, `monarch_blocks`) keeps the preset. The integer decoder rejects experimental configs (`presets.require_preset`), and `cascade.fpga.gen` inherits this check because it reads a bit-exact integer export. The rapids fused training step runs only on the unchanged rapids preset ([kernels.md](kernels.md)).

`integer` True requires the `inverted` block with `monarch` True, `groups` -1 and `act` `leaky`. A dense float decoder (`monarch` False, `groups` 1, either block) has a bf16 inference form that folds its BatchNorms (`DecoderConfig.foldable`). Other float forms have no inference form; `eval sweep --form train` scores them.

## Quantization

### Dense forms: `fold`

`quant.fold.prepare_for_inference` ([fold.py](../src/cascade/model/quant/fold.py)) converts a trained dense float decoder in place. It folds each block BatchNorm into a neighboring linear layer and each post-add BatchNorm into a per-channel affine transform. Bottleneck blocks fold each BatchNorm into the preceding layer. Inverted blocks fold the post-convolution BatchNorm into the expand map and its bias. Folding runs on the CPU so the folded weights do not depend on the device. `eval sweep --form deployed` runs the folded decoder under bf16 autocast.

### Integer QAT

The rapids decoder trains with quantization in the loop ([qat.py](../src/cascade/model/quant/qat.py)):

- Forward passes round weights to their INT8 or INT4 grids and FPGA INT8 activations to their grids with learned scales.
- Rounding passes gradients straight through; each scale gets the LSQ-style gradient.
- BatchNorm uses batch statistics in training and running statistics in evaluation.
- `Decoder.init_scales` sets activation scales from one batch by mapping the 0.9999 quantile of |activation| to 127; DDP averages scales across ranks.

| Tensor | Format |
|--|--|
| Activations, embedding through head | INT8, one learned scale per tensor |
| Expand output | INT8, the leaky quantizer, one learned scale per layer |
| Depthwise weights | INT8, one scale per channel, shared by the target types |
| Monarch weights | INT4 in [-7, 7], one scale per row |
| Pool sum | integer |
| Tail | fp32, table sigmoid and tanh |

To match the integer datapath, the leaky quantizer rounds pre-activation u to expand grid s_e and shifts negative codes right by 3 (floor):

    r = clamp(round(u / s_e), -1024, 127)
    code = floor(r / 8) if r < 0 else r        (codes in [-128, 127])

Inside the clamp, the gradient is 1 where u >= 0 and 1/8 where u < 0.

Depthwise quantization folds the running BatchNorm gain into the weights. Each row scale snaps up by a factor in [1, 2) so every wide requant is a power of two.

On surface and color codes, residual contract rows snap to s_skip / 2^j (`snap_contract`). In evaluation, a residual step matches the integer decoder by forming its output in one requant of the skip codes and contract output.

## Integer decoder

- `IntegerConstants.from_qat(model, code)` ([integer.py](../src/cascade/model/quant/integer.py)) quantizes a trained rapids model into the constants of the integer datapath, the arrays of the export ([integer_spec.md](integer_spec.md)).
- `QuantizedDecoder(constants)` runs those constants bit for bit.
- `FastDecoder` ([fast.py](../src/cascade/model/quant/fast.py)) computes the same bits as `QuantizedDecoder` faster.

The PyTorch code is the reference for every GPU kernel and runs on any device.

## Add your own code

A new code needs three pieces. It then trains and evaluates on the PyTorch reference path with no other edit.

1. A code class implementing the fields and `schedule` method of the `Code` protocol ([base.py](../src/cascade/simulate/codes/base.py)). Check coordinates must be integer sites; the input layout comes from them. Give the class a distance `d` unless every config sets `circuit.rounds`.
2. A stencil builder that maps the code to `CodeStencils` ([stencil.py](../src/cascade/model/stencil.py)): one block's trunk stencils, the head stencil onto data qubits, `pool_weight`, `input_index` and `layout`. Use `offset_table` to build a neighbor table from site coordinates and tap offsets; see `surface_stencils` and `color_stencils` as examples. Leave `geometry` as None and `snap_contract` as False.
3. A `Family` entry in `FAMILIES` ([families.py](../src/cascade/families.py)) under a new family name. Provide the code class, a function that builds the code from the `code` config (`d` and `name`), the stencil builder, `rounds_per_d` (default rounds equal `rounds_per_d * d`), `decompose` (whether sinter tasks decompose the DEM for matching) and `design` (None).

Select the code with `code.family=NAME code.name=CODE_NAME code.d=D`, where `code.name` matches the code's `name`. For a permanent family, add `conf/code/NAME.yaml` like `surface.yaml`. A script or test can register a family at run time: `FAMILIES["NAME"] = Family(...)`. [test_families.py](../tests/model/test_families.py) registers and trains one this way.

Fast kernels require a `geometry` and exist only for the surface grid, the BB torus and color tiles. Integer export and the FPGA flow require a `design` and exist only for `surface`, `color` and `bb`.
