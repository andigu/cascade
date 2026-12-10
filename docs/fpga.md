# FPGA decoders

The rapids preset runs on the AMD Versal Premium VP1802. [`src/cascade/fpga`](../src/cascade/fpga) generates decoder RTL from an integer export ([integer_spec.md](integer_spec.md)), co-simulates it against the NumPy integer reference and runs the Vivado flow. Zenodo record [10.5281/zenodo.24360244](https://doi.org/10.5281/zenodo.24360244) holds the routed builds.

## Toolchain

| Tool | Version | Use |
|--|--|--|
| AMD Vivado | 2025.2.1 | Synthesis, place and route |
| Target part | `xcvp1802-vsva5601-3HP-e-S` | Every build |
| da4ml | 0.6.0 (`fpga` extra) | Constant-weight Monarch cores |
| Verilator | 5 | Co-simulation |
| Icarus Verilog | any recent | Unit testbenches |

`pyproject.toml` pins da4ml. The ASIC estimate uses its own tools ([`asic/README.md`](../src/cascade/fpga/asic/README.md)).

## Package layout

| Path | Contents |
|--|--|
| `gen/` | Generators: `framework.py` (shared) plus `surface.py`, `color.py` and `bb.py` (per code) |
| `rtl/` | Decoder SystemVerilog ([`rtl/README.md`](../src/cascade/fpga/rtl/README.md) lists the modules) |
| `cosim/` | Co-simulation harness (`harness.py`) and one module per code |
| `synth/` | Vivado scripts |
| `asic/` | ASAP7 estimate of a surface decoder |
| `flow.py` | Flow of the final builds |
| `builds.json` | One entry per final build |

Generated files and simulation builds go to `BUILD` (`cascade.fpga.BUILD`): `$CASCADE_BUILD/fpga` when `CASCADE_BUILD` is set, otherwise `build/fpga` in the working directory.

## Builds

Each `builds.json` entry specifies a training recipe (`recipe`, with optional Hydra `overrides`), code (`design`), generator arguments (`args`) and chips. Two-FPGA builds also set the inter-chip link delay in clock cycles (`link_cycles`).

| Recipe | Builds | Chips |
|--|--|--|
| `rapids_surface_d3` | `surface_compact_d3` | 1 |
| `rapids_surface_d7` | `surface_compact_d7`, `surface_fast_d7` | 1 |
| `rapids_surface_d11` | `surface_compact_d11`, `surface_fast_d11` | 1 |
| `rapids_surface_d15` | `surface_compact_d15`; `surface_fast_d15` | 1; 2 |
| `rapids_surface_d19` | `surface_compact_d19`; `surface_fast_d19` | 1; 2 |
| `rapids_color_d3` | `color_compact_d3`, `color_fast_d3` | 1 |
| `rapids_color_d7` | `color_compact_d7`, `color_fast_d7` | 1 |
| `rapids_color_d11` | `color_compact_d11`, `color_fast_d11` | 1 |
| `rapids_color_d15` | `color_compact_d15`; `color_fast_d15_chip1` and `color_fast_d15_chip2` | 1; 2 |
| `rapids_bb144` | `bb144_w32nb4` | 1 |
| `rapids_bb144 decoder.width=64 decoder.monarch_blocks=8 run_name=rapids_bb144_w64` | `bb144_w64nb8` | 1 |
| `rapids_bb144 decoder.width=128 decoder.monarch_blocks=8 run_name=rapids_bb144_w128` | `bb144_w128nb8_split2` | 2 |

`color_fast_d15` uses two entries; chip 2 adds `--tail-opnd-reg`.

Each chip sets `part` (`a` or `b` in two-FPGA builds, otherwise `null`) and per-stage Vivado environments (`synth`, `place`, `route`). Each stage sets `CASCADE_SYNTH_PERIOD`, `CASCADE_ROUTE_PERIOD` and `CASCADE_PLACE_UNCERTAINTY`. `CASCADE_ROUTE_PERIOD` sets the placement clock period in `place` and the routing clock period in `route`.

## Flow

1. Export integer constants from a checkpoint or a random calibrated model for RTL tests:

   ```sh
   python -m cascade.export integer RUN [OUT.npz]       # default RUN/export.npz
   python -m cascade.export random surface|color|bb OUT.npz [--d D] [--seed S]
   ```

2. Generate a final build into `BUILD/gen/<build>` or a custom design into `BUILD/gen/<design>`:

   ```sh
   python -m cascade.fpga.flow gen <build> --export EXPORT.npz
   python -m cascade.fpga.gen surface|color|bb --export EXPORT.npz [--round-cycles N] [options]
   ```

   `flow gen` checks that the export matches the build's recipe (the code and every decoder field of its `config` key) and runs the generator with the build's options. `python -m cascade.fpga.gen X --help` lists options for design X. `--round-cycles` sets the clock cycles per round. Without it, surface and BB take one cycle per site, and color takes the fewest its layout needs. The surface tail needs longer rounds, and the generator reports the minimum (101 for the random export at d = 5). The generator writes `decoder_params_pkg.sv`, da4ml cores, floorplan data and `manifest.json`.

3. Compare every RTL stage against the NumPy integer reference (`cascade.model.quant.reference:np_decoder`):

   ```sh
   python -m cascade.fpga.flow cosim <build>      # 2 shots of 6 rounds
   python -m cascade.fpga.flow signoff <build>    # 2 shots of 3d rounds
   python -m cascade.fpga.cosim surface|color|bb [--shots N] [--rounds N] [--link N]
   ```

   `flow` co-simulates a build's generated directory with a fixed link delay of `link_cycles` clock cycles for two-FPGA builds. `cosim` runs a generated design directly with a link delay of 1 clock cycle. `--link N` overrides either default to N clock cycles.

4. For synthesis, place and route, print task lines for one stage and submit them with [`scripts/slurm/vivado.sbatch`](../scripts/slurm/vivado.sbatch):

   ```sh
   python -m cascade.fpga.flow tasks surface_compact_d3 --stage synth > synth.tasks
   mkdir -p logs
   sbatch scripts/slurm/vivado.sbatch synth.tasks   # the job log goes to logs/vivado-<job>.out
   python -m cascade.fpga.flow status surface_compact_d3
   ```

   Synthesis runs `synth/common/synth.tcl`; place and route run `synth/common/impl.tcl`. `synth/common/checks.tcl` runs the structural checks in each chip's floorplan data. `status` lists stages with checkpoints.

5. Chip signoff requires routing at the route-stage `CASCADE_ROUTE_PERIOD` with WNS >= 0 and WHS >= 0, full routing from `report_route_status` and a passing `flow signoff` on the trained export.

## Settings

Export these site environment variables before running `vivado.sbatch`. The job uses `CASCADE_REPO` as the repository path, or the submit directory if unset.

| Variable | Meaning |
|--|--|
| `CASCADE_VIVADO_SETTINGS` | Path to Vivado's `settings64.sh` |
| `XILINXD_LICENSE_FILE` | License server (`port@host`) |
| `CASCADE_LIC_TUNNEL_HOST`, `CASCADE_LIC_TUNNEL_KEY`, `CASCADE_LIC_TUNNEL_PORTS` | Optional SSH tunnel to the license server (default ports `"2100 2101"`) |
| `CASCADE_FPGA_WORK_ROOT` | Work root: `flow tasks` sets `CASCADE_FPGA_WORK` to `CASCADE_FPGA_WORK_ROOT/flow/<build>/<chip>/<stage>` |
| `CASCADE_LOGS` | Logs of task-file runs (default `<repo>/logs`) |

`flow tasks` sets these environment variables for the Vivado scripts from `builds.json`. The headers of `synth/common/common.tcl`, `synth.tcl` and `impl.tcl` document each one.

| Variable | Meaning |
|--|--|
| `CASCADE_DESIGN`, `CASCADE_GEN_DIR` | Code (`surface`, `color` or `bb`) and its generated directory |
| `CASCADE_PART` | `a` or `b` in a two-FPGA build; unset for one chip |
| `CASCADE_SYNTH_PERIOD`, `CASCADE_ROUTE_PERIOD` | Clock periods for synthesis and for place and route (ns) |
| `CASCADE_PLACE_UNCERTAINTY` | Extra setup uncertainty (ns) for placement and the placed `phys_opt_design` |
| `CASCADE_ROUTE_UNCERTAINTY` | Extra setup uncertainty (ns) for `route_design` and the post-route `phys_opt_design` (default 0) |
| `CASCADE_FPGA_WORK` | Directory for checkpoints and reports |
| `CASCADE_STAGE`, `CASCADE_SYNTH_DCP`, `CASCADE_PLACED_FROM` | `impl.tcl` stage (`place`, `route` or `all`) and its input checkpoints |
| `CASCADE_OPT_DESIGN` | `1` runs `opt_design` before the floorplan |
| `CASCADE_PLACED_PHYSOPT` | Stage for the placed `phys_opt_design`: `place` (default) or `route` |
| `CASCADE_POST_ROUTE_PHYSOPT` | `always` (default) or `failing` (runs post-route `phys_opt_design` only when routing misses the clock period) |
| `CASCADE_UNLOCK_EXTRA`, `CASCADE_FORCE_REPL` | Register-name patterns that clear `DONT_TOUCH` before the placed `phys_opt_design`; `CASCADE_FORCE_REPL` also replicates their output nets |

## Datapaths

Every decoder streams syndrome sites through a fixed pipeline, matching `QuantizedDecoder` ([integer_spec.md](integer_spec.md)) bit for bit. `rtl/common` holds shared modules.

### Surface

`rtl/surface` holds the RTL (top `decoder_top`). Each trunk layer (`conv_layer`) reads a 3 x 3 x 3 window of rounds t - 1, t and t + 1 from line and temporal buffers. DSP58 cascades compute the depthwise convolution, two da4ml cores compute the Monarch expand and contract, and `post_norm` runs the residual stage. `data_head` reads the logical column, and `fp32_tail` runs the tail on DSPFP32s. Compact builds process one site per clock cycle; fast builds process two (`--sites-per-clock 2`). `--split K` puts layers K and up, the head and the tail on part b.

### Color

`rtl/color` holds the RTL (top `color_top`). Each trunk layer (`color_layer`) stores rounds t - 1, t and t + 1 in banked frame memory and reads a tile with its 6 neighbors in one clock cycle. Compact builds process one tile every 4 clock cycles (II = 4), with Monarch cores reading 2-bit slices of each lane per clock cycle. Fast builds process one tile per clock cycle (`--ii 1`). `color_head` computes the head over the center logical's data qubits, and `fp32_tail` runs the tail.

### BB

`rtl/bb` holds the RTL (top `bb_top`). Each block runs a check-to-data and a data-to-check `bb_half_step` at one site per clock cycle (144 clock cycles per round). Each half-step reads 6 neighbors from each of 2 frames in banked frame memory. The head runs one extra check-to-data half-step. `bb_pool` sums the head output over the 12 basis logicals, and `bb_tail` runs the 12 tails in turn on DSPFP32 chains.

## Verification

| Command | Needs | Checks |
|--|--|--|
| `uv run pytest tests/fpga` | the `fpga` extra | Generator, floorplan and flow tests; training to `flow gen` for `surface_compact_d3` |
| `uv run pytest -m cosim tests/fpga` | Verilator 5, Icarus Verilog | RTL of random exports for every code against the NumPy integer reference, Verilator lint, unit testbenches and the chain through `flow cosim` |
| `make -C src/cascade/fpga/rtl test` | Icarus Verilog | Unit testbenches in `rtl/tb` (variables in the Makefile header) |
| `python -m cascade.fpga.flow signoff <build>` | Verilator 5 | Full-size build with its trained export |

`synth/common/xsim_units.tcl` runs the unit testbench for every module using `fp32_macc_hw` in Vivado `xsim` against the AMD Floating-Point IP simulation model.
