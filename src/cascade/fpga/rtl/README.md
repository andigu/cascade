# Decoder RTL

Hand-written SystemVerilog for the streaming decoders. The file lists name every decoder source file; the Makefile (Verilator, Icarus) reads them in this order:

1. `common_pkg.f`: `common/` packages (`decoder_pkg`, `fp32_pkg`);
2. generated `decoder_params_pkg.sv`, which imports `decoder_pkg`;
3. `common.f`: `common/` modules, which may import `decoder_params_pkg`;
4. `surface.f`, `color.f` or `bb.f`: the code's package first, then its modules;
5. generated cores, `cores/*/*.v`.

`python -m cascade.fpga.gen <design>` writes the generated files (the constant package and da4ml cores) to `$(CASCADE_BUILD)/fpga/gen/<design>` ([`docs/fpga.md`](../../../../docs/fpga.md)).

## Simulate

Run these commands in this directory:

```sh
make test                                  # every unit testbench of tb/, in parallel
make run TB=conv_layer                     # one testbench (Icarus)
make verilate DESIGN=surface               # co-simulation model of a code (surface, color, bb; Verilator)
make lint DESIGN=color                     # elaborate the top of a code (Verilator)
```

The surface targets generate their package and test vectors from a random export. Color and BB targets read a directory that `python -m cascade.fpga.gen color|bb` wrote first. `PYTHON` runs the cascade package, by default `uv run --extra fpga python`.

Each `tb/tb_<module>.sv` checks one module against a reference model and prints PASS or FAIL. `tb_decoder_top` checks full surface decoder dataflow on Verilator. Three co-simulation testbenches write traces that `cosim` checks bit-exactly:

- `tb_decoder_cosim` for `python -m cascade.fpga.cosim`
- `color/tb/tb_color_cosim.sv` for `python -m cascade.fpga.cosim color`
- `bb/tb/tb_bb_cosim.sv` for `python -m cascade.fpga.cosim bb`

All three include `tb/latency_probe.svh`, which defines decision latency from the edge that registers a shot's last input word to the last edge where a register can capture a decision with valid high. Two-FPGA runs join their parts with the fixed delay in `tb/link_delay.svh`. Surface and color testbenches probe the FP32 tail with `tb/tail_probes.svh`.

## Shared modules (`common/`)

| Module | Role |
|---|---|
| `decoder_pkg` | Code-independent bit widths, latencies and types; no shape or define |
| `fp32_pkg` | FP32 helpers: conversion, soft operators for synthesis, exact operators for simulation |
| `delay_line` | Fixed-latency delay for control signals and buses |
| `dsp58_dot3`, `systolic_skew` | One DSP58 three-term dot product; input skew for the cascade |
| `requant` | Multiply, round half up at a fixed shift and saturate to INT8 |
| `shift_requant` | Power-of-two requant as a fabric rounding shift, with optional ReLU or leaky ReLU |
| `dw_channel` | One depthwise channel: NG cascaded DSP58 dot3 stages and rounding-shift requant; weights from port (surface) or select-indexed constant table (color, BB); one requant per slice (color II 4) |
| `monarch`, `monarch_serial_core` | Monarch pointwise stage: generated expand and contract cores with leaky expand requant; parallel INT8 lanes (surface, BB) or serial lane slices with accumulators (color) |
| `post_norm` | Post-norm residual stage, one DSP58 per channel (`docs/integer_spec.md`): pre-adder form (surface, color) or split form for a large main shift (BB) |
| `ram_1r1w` | Memory with one registered read port and one write port (block RAM on FPGA, fakeram macro in ASIC port) |
| `frame_mem`, `bank_ram` | Banked frame memory for color layers (ring mode: 3 slots, one write port per bank) or BB half-steps (parity mode: 4 slots in even and odd RAMs) |
| `skip_fifo` | Residual path delay (surface: from the temporal buffer's t-1 slice) |
| `folded_layer` | INT8 dense or depthwise layer folded over F cycles on DSP58 cascades, with bias and requant (head depthwise) |
| `head_core` | Core of both check-to-data heads: folded depthwise, head Monarch cores with requants and sum over a round's data qubits (flat or banked for wide heads) |
| `marker_chain` | Control markers for one trunk layer (surface, color): one delay line per bit; SLR-crossing TX, RX and distribution registers; early-marker copies for temporal-buffer banks |
| `round_ctrl` | Valid and frame thread (surface, color): P sites every II cycles, rounds of ROUND_CYCLES, checkerboard site type (surface), shot requests and post-shot flush rounds |
| `embedding` | Code-to-INT8 embedding for all codes: P sites per cycle (surface), code copies per channel group with latency 2 (color, `GROUP_CH`), inside `bb_ctrl` (BB) |
| `stream_pipe` | Stream register stages (valid, data, meta): SLR crossings (TX, RX and distribution stages; `cascade.fpga.gen surface --straddle-layers` places one inside a layer after depthwise), link RX/TX stages, surface interlayer/straddle pipes and BB stream pipes |
| `fp32_macc_hw` | FP32 multiply-add `a*b + c`; with `FP_DSP_IP`, instantiates `fp_macc_ip` on DSPFP32 |
| `fp32_dot_tree` | FP32 dot product with bias on a balanced `fp32_macc_hw` tree (surface, color) |
| `fp32_dot_chain`, `fp32_chain_cell`, `fp32_chain_vec` | FP32 dot product with bias on a DSPFP32 cell chain and its shared vector operand (BB) |
| `fp32_lut` | Table sigmoid or tanh: one DSPFP32 add makes the table index |
| `int_to_fp32` | Dequantize per-round sum to FP32 (surface, color) |
| `gru_gate_lane` | Elementwise GRU pipeline for one hidden unit: gates, sigmoid and tanh tables, new state (`gru_cell` and `bb_tail` gate lanes) |
| `gru_cell` | Linear + leaky ReLU and one GRU step per round; one pre-GRU engine, six gate engines, `gru_gate_lane` lanes (surface, color) |
| `linear_readout` | FP32 logit and decision (surface, color) |
| `fp32_tail` | FP32 tail (surface, color): `int_to_fp32`, optional input register (color), `gru_cell`, `linear_readout` |

## Surface decoder (`surface/`)

| Module | Role |
|---|---|
| `surface_pkg` | Surface constants (grid, stencil, head fold, layout masks) from the generated package |
| `decoder_top` | Top level: control, embedding, conv stack, SLR boundaries, head, FP32 tail |
| `conv_layer` | One residual block: temporal buffer, window, depthwise, Monarch, post-norm |
| `temporal_buffer` | Layer input for rounds t-1 and t-2 (BRAM) |
| `window_assemble`, `line_buffer` | Centered 3×3 spatial stencil over three rounds; 27-tap windows |
| `depthwise_conv` | 3×3×3 depthwise convolution: one `dw_channel` (9 cascaded DSP58s) per channel |
| `depthwise_channel_lut` | Depthwise channel in fabric LUTs for `cascade.fpga.gen surface --dw-lut-blocks`: same result and latency, no DSP58 |
| `data_head` | Check-to-data head for the logical column: 2x2x2 data-qubit windows and window queue feeding `head_core` (sum over d data qubits) |

## Color decoder (`color/`)

| Module | Role |
|---|---|
| `color_pkg` | Color RTL pipeline latencies |
| `color_top` | Top level: control, embedding, trunk layers, head and `fp32_tail` |
| `color_layer` | One trunk step: frame memory, depthwise, Monarch, post-norm residual |
| `color_dw_serial` | Channel-serial trunk depthwise: one `dw_channel` cascade per slice channel, shared slice/valid pipe and slice collect |
| `color_head` | Tile-to-data head on the center logical: fire schedule, spill and window sequencers feeding `head_core` (C-channel sum per round) |

## BB decoder (`bb/`)

| Module | Role |
|---|---|
| `bb_pkg` | Stream format and stage latencies |
| `bb_top` | Top level: control and embedding, half-steps, pool and FP32 tail |
| `bb_ctrl` | Frame stream and embedding: one check site per clock |
| `bb_half_step` | One check-to-data or data-to-check half-step at one site per clock |
| `bb_pool` | Sum of head output over each basis logical operator's support |
| `bb_tail` | FP32 tail for the 12 basis logical operators: Linear + leaky ReLU, one GRU step on `gru_gate_lane` lanes and readout |

## Defines

- `SYNTHESIS`: uses synthesizable models (DSP58 primitive, soft FP32 fallback).
- `FP_DSP_IP`: uses the AMD Floating-Point IP (`fp_macc_ip`) for FP32 multiply-add. `common.tcl` (`create_fp_ips`) creates the IP with C_Latency `fp32_pkg::FP_LAT` and no operation channel; it fails on any other value.
- `FP_IP_HOLD`: selects the behavioral model in `fp32_macc_hw`, whose pipe advances only on valid.

`synth/common/synth.tcl` sets `SYNTHESIS` and `FP_DSP_IP`. Without them or `FP_IP_HOLD`, simulation models the IP in `fp32_macc_hw` at `fp32_pkg::FP_LAT` (4) cycles, and every stage advances every cycle as in the NonBlocking IP. The Makefile runs `tb_fp32_macc_hw` on both models.
