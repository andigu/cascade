# ASIC estimate (ASAP7)

This flow estimates area, clock and power of a surface decoder ASIC using
OpenROAD-flow-scripts (ORFS) and the ASAP7 predictive 7 nm PDK. It places and
routes one trunk `conv_layer` and multiplies by depth for the trunk total.
Yosys synthesizes the rest of the decoder (control, embedding, head, INT→FP32,
GRU and readout) for area only.

## Files

| Path | Role |
|---|---|
| `port.sh` | Builds the ASIC source tree from package RTL and a generated directory |
| `rtl/asic_dw_channel.sv`, `rtl/asic_dot3_const.sv` | Constant-weight depthwise channel (`CASCADE_CONST_WEIGHTS=1`); `ASIC_PIPE` adds a register per stage |
| `rtl/post_norm_pipe.sv` | Post-norm stage with an extra multiply register (`CASCADE_PIPE=1`) |
| `rtl/asic_layer.sv` | Top of a whole-layer run: trunk layer `ASIC_LAYER` with plain ports |
| `rtl/asic_rest.sv` | Split block: layer without depthwise and Monarch stages (`conv_layer_rest` from `port.sh`) |
| `rtl/asic_dw_slice.sv` | Split block: 16 channels of the depthwise stage |
| `rtl/asic_monarch.sv` | Split block: Monarch stage |
| `rtl/conv_layer_stub.sv` | Empty `conv_layer` for synthesizing the rest of the decoder |
| `fakeram/make_fakeram.py` | Writes LEF and Liberty for the 1R1W macro `fakeram7_1r1w_400x64` |
| `orfs/config.mk`, `orfs/constraint.sdc` | ORFS design config and constraints for layer blocks |
| `orfs/config_rest.mk` | ORFS config for the rest of the decoder (synthesis only) |
| `orfs/run_flow.sh` | One ORFS run in a Singularity image |
| `orfs/collect.py` | One CSV row of metrics per finished run |
| `orfs/signoff.tcl` | Worst setup and hold of a routed run |
| `sim/asic_layer_probe.sv` | Records one layer's ports in RTL cosim |
| `sim/tb_layer_gl.sv`, `sim/asic_layer_split.sv` | Replays the probe into the layer with any block as a netlist |
| `sim/run_gl.sh`, `sim/run_rtl_replay.sh` | Gate-level and RTL replay on Verilator |
| `sim/lib2v.py`, `sim/fakeram_model.v`, `sim/rename_modules.py` | Cell models from Liberty, macro model and netlist module renaming |

## Port

`port.sh <generated> <out>` copies package RTL and generated files to `<out>`
and applies the base port:

- `common/dsp58_dot3.sv`: moves the DSP58 branch from `SYNTHESIS` to
  `VENDOR_DSP58` so Yosys takes the behavioral branch.
- The temporal buffer keeps each bank of the t-1 and t-2 rounds in a
  `ram_1r1w`, which `ASIC_FAKERAM` maps to the fakeram macro.
- Every other array (line buffers, skip FIFO, skews, pads, delay lines)
  becomes flops. Weights stay constants as the generator writes them.
- `surface/conv_layer_rest.sv`: copies `conv_layer` with its depthwise and
  Monarch stages as ports for split place and route.

Two options change the RTL further:

- `CASCADE_CONST_WEIGHTS=1`: each depthwise DSP stage registers the one-bit
  site type instead of the 24-bit weight word, making each product a constant
  multiply. Latency does not change.
- `CASCADE_PIPE=1`, with `CASCADE_CONST_WEIGHTS=1`: each depthwise DSP stage
  registers its three products before the sum. The post-norm multiply reduces
  the signed digits of its constant with a carry-save tree in one clock and
  adds the two words in the next. This adds 2 clocks per layer to decision
  latency.

Check each port with cosim: `CASCADE_FPGA_RTL=<out>/rtl python -m cascade.fpga.cosim surface
--gen-dir <out>/generated --reference MODULE:FUNCTION`. Pass `--codes FILE.npy`
to run on sampled syndromes instead of random codes. Pass
`--plusarg +LAYER_PROBE=FILE` to record one layer's ports for replay.

## Split place and route

The flow splits a layer into three block types, each a separate ORFS run:
`asic_rest` (stencil, temporal buffer, skip FIFO and post-norm stage),
`asic_dw_slice` and `asic_monarch`. `sim/asic_layer_split.sv` wires the blocks
like `conv_layer` and probe replay checks the split against RTL. The layer is
the sum of the blocks.

Block ports have registers on both sides. `constraint.sdc` gives each port
20 % of the period as external delay with no hold repair.

## Run

The ORFS image sees only `CASCADE_ASIC_WORK`. Place the ported tree and a
copy of this directory there, where `orfs/run_flow.sh` looks by default. Run from this
directory:

```sh
W=<scratch>
CASCADE_CONST_WEIGHTS=1 CASCADE_PIPE=1 bash port.sh <generated> $W/d19/tree
cp -R . $W/d19/asic
python $W/d19/asic/fakeram/make_fakeram.py --depth 400 --width 64
CASCADE_ASIC_WORK=$W CASCADE_ASIC_TOP=asic_dw_slice NUM_CORES=6 bash orfs/run_flow.sh 800 dw0
```

`CASCADE_ASIC_TOP` selects the block, `CASCADE_ASIC_DW_C0` the first channel
of a depthwise slice and `CASCADE_ASIC_LAYER` the trunk layer. The ORFS corner
is TC: typical libraries, 0.7 V, 25 °C, RVT cells.

Collect metrics with `orfs/collect.py <run dir> ...`.
