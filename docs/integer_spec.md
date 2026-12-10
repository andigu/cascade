# Integer export

The rapids preset deploys an integer decoder. Its export file holds every constant and the FPGA computes it bit for bit.

- `IntegerConstants` ([src/cascade/model/quant/integer.py](../src/cascade/model/quant/integer.py)) holds the arrays on this page. `IntegerConstants.from_qat` derives them from a trained model and checks their bounds. `to_arrays()` returns them as a dict of NumPy arrays and `from_arrays` reads them back.
- `QuantizedDecoder(constants)` runs the constants as the bit-exact reference.
- `np_decoder` ([src/cascade/model/quant/reference.py](../src/cascade/model/quant/reference.py)) is an independent NumPy reference that reads only the export file.
- [src/cascade/model/quant/hardware.py](../src/cascade/model/quant/hardware.py) holds the shifts and port widths the integer decoder and RTL generators share.

[architecture.md](architecture.md) describes the float model and quantization-aware training.

## Commands

    python -m cascade.export integer RUN [OUT.npz]
    python -m cascade.export finalize RUN [OUT.ckpt] --export [OUT.npz]
    python -m cascade.export random {surface,color,bb} OUT.npz [--d D] [--seed S]

`finalize` recalibrates BatchNorm statistics before export. It writes `RUN/final.ckpt` and, with `--export`, `RUN/export.npz` unless you pass other paths. `integer` also defaults to `RUN/export.npz`. `random` exports a random calibrated model for RTL tests. Each command prints the file's sha256. One checkpoint gives the same constants on every host.

## Stage arithmetic

The schema below names the stage constants. Requant converts a wide accumulator to INT8:

    code = clamp((acc * rq + 2^27) >> 28, -128, 127)

Every `rq` is a power of two `2^(28 - m)`, so the RTL computes requant as a rounding shift by `m`. The residual stage adds skip codes `x` and contract accumulator `acc` for channel `c` with one rounding:

    p    = ((x * M_skip[c]) << j_skip[c]) + ((acc * M_main[c]) << j_main[c]) + C[c]
    code = clamp(p >> k[c], -128, 127)

`C[c]` holds the BatchNorm shift and rounding offset `2^(k[c] - 1)`. On surface and color codes, `M_skip = M_main`. On BB codes, each term has its own 16-bit mantissa. The tail (`QuantizedDecoder.tail`) runs in fp32 with lookup-table sigmoid and tanh.

## Export schema

Conventions:

- All time axes are newest-first.
- `n` is the step count: `depth + 1` (surface, color) or `2 depth + 1` (BB). Every per-step array places the head last except surface and color `depthwise_weight`, whose head taps occupy `head_depthwise_weight`. For BB block `b`, step `2b` is check-to-data and `2b + 1` is data-to-check.
- `r` is the residual step count (`depth` for all codes).
- Monarch factors have shape `[step][block][out][in]` across `nb` blocks, with `E = expansion x C`.
- `G` is `gru_hidden`, `K` is the number of basis logicals and `w` is their weight.

| Key | dtype | Shape | Meaning |
|--|--|--|--|
| `decoder` | str | () | "surface", "color" or "bb" |
| `code` | int32 | (1,) or (2,) | (d,), or (l, m) for BB |
| `input_index` | int32 | (sites,) | cell of the flattened syndrome grid of each trunk site |
| `embedding` | int8 | (rows, C) | one row per syndrome code; row 0 is zero |
| `depthwise_weight` | int8 | see below | [step][channel][target type][time tap][spatial tap] |
| `depthwise_rq` | uint32 | (n, C) | depthwise requant multiplier |
| `shifts` | int8 | (2,) | [28, 28]: depthwise shift, wide shift |
| `expand_w1` | int8 | (n, nb, C/nb, C/nb) | first expand factor |
| `expand_w2` | int8 | (n, nb, E/nb, C/nb) | second expand factor |
| `expand_bias` | int32 | (n, E) | expand bias, accumulator units |
| `expand_rq` | uint32 | (n, E) | expand requant |
| `contract_w1` | int8 | (n, nb, C/nb, E/nb) | first contract factor |
| `contract_w2` | int8 | (n, nb, C/nb, C/nb) | second contract factor, gamma folded in |
| `contract_rq` | uint32 | (n - r, C) | requant of non-residual steps: BB check-to-data steps, then the head |
| `residual_skip_mult` | int32 | (r, C) | M_skip |
| `residual_skip_shift` | uint8 | (r, C) | j_skip |
| `residual_mult` | int32 | (r, C) | M_main |
| `residual_main_shift` | uint8 | (r, C) | j_main |
| `residual_offset` | int64 | (r, C) | C |
| `residual_shift` | uint8 | (r, C) | k |
| `pool_support` | int32 | (K, w) | head output sites of each basis logical |
| `negative_slope_shift` | int8 | (1,) | 3, leaky shift after expand and pre-GRU; `from_arrays` requires it |
| `dequant_scale` | float32 | (1,) | s_head / sqrt(w) |
| `pre_gru_weight`, `pre_gru_bias` | float32 | (C, C), (C,) | pre-GRU layer, C to C |
| `gru_weight_ih`, `gru_bias_ih` | float32 | (3G, C), (3G,) | GRU input gates r, z, n |
| `gru_weight_hh`, `gru_bias_hh` | float32 | (3G, G), (3G,) | GRU hidden gates r, z, n |
| `readout_weight`, `readout_bias` | float32 | (G,), (1,) | readout, scale folded in |
| `config` | str | () | JSON of `code` (the code name) and `decoder` (every `DecoderConfig` field). `cascade.export` writes it; `IntegerConstants.to_arrays()` does not. `flow gen` compares it with the build's recipe and refuses an export without it |

Code-specific keys and shapes:

| Key | dtype | Surface | Color | BB | Meaning |
|--|--|--|--|--|--|
| `embedding` rows | | 3 | 9 | 3 | syndrome codes; color: tile code 3x + z |
| `depthwise_weight` | int8 | (depth, C, 2, 3, 9) | (depth, C, 1, 3, 7) | (n, C, 2, 2, 6) | surface and color arrays hold trunk only |
| `head_depthwise_weight` | int8 | (C, 2, 2, 4) | (C, 2, 2, 3) | - | head taps: [channel][parity or sublattice][time tap][tap k] |
| `site_x_parity` | int8 | (1,) | - | - | X sites have (y + x) % 2 equal to this |
| `logical_column` | int32 | (1,) | - | - | data-grid column of the logical |
| `trunk_neighbors` | int32 | - | (N, 7) | - | tile that trunk tap k reads per tile; -1 reads zero |
| `head_tiles` | int32 | - | (U,) | - | tiles the head reads, in order |
| `head_neighbors` | int32 | - | (w, 3) | - | `head_tiles` index that head tap k reads per data qubit; -1 reads zero |
| `head_target_type` | int8 | - | (w,) | - | sublattice of each head data qubit |
| `tile_coords` | int32 | - | (N, 2) | - | (x, y) of each tile in `ColorCode` brick coordinates |
| `c2d_neighbors` | int32 | - | - | (2lm, 6) | check sites of each data site |
| `d2c_neighbors` | int32 | - | - | (2lm, 6) | data sites of each check site |

`N` is the tile count and `U` is the number of tiles the head reads. Surface depthwise tap indices are `k = 3 ky + kx` (trunk) and `k = 2 ky + kx` (head). Color trunk tap `k` reads the tile at offset `TILE_NEIGHBORS[k]` (`simulate/codes/color.py`). `IntegerConstants.from_qat` checks that the exported first trunk and head stencils match the decoder.

## Trace

`QuantizedDecoder.trunk(x, trace)` and `pool(h, trace)` record every stage into `trace`. Each step `name` (`block{i}` for surface and color; `block{b}_to_data` and `block{b}_to_check` for BB; `head`) writes `{name}_depthwise`, `{name}_expand`, `{name}_main` (contract accumulator) and `{name}` (output codes). `tail(pooled, trace)` writes fp32 `x0`, `m` (post-activation pre-GRU output) and `h`. `np_decoder` writes the same keys plus `pooled`. Co-simulation compares the RTL against these traces.
