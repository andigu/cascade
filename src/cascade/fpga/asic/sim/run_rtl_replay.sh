#!/bin/bash
# run_rtl_replay.sh <tree> <probe file> <out dir> [split]: replays the probe
# into the RTL of layer CASCADE_ASIC_LAYER (default 8) on Verilator. With
# "split" the layer is asic_layer_split.sv (the blocks of the split place and
# route); otherwise it is rtl/asic_layer.sv. Both must print PASS.
set -euo pipefail
tree=$1; probe=$2; out=$3; mode=${4:-whole}
HERE=$(cd "$(dirname "$0")" && pwd)
A=$HERE/..
mkdir -p "$out"
defs=$(sed 's/^/-D/' "$tree/defines.txt" | tr '\n' ' ')
files=$(grep -v -e '/asic_layer.sv$' "$tree/synth.f" | tr '\n' ' ')
h=$(sed -n 's/.*localparam int PARAM_CHANNELS = \([0-9]*\);.*/\1/p' "$tree/generated/decoder_params_pkg.sv")
if [ "$mode" = split ]; then
  top="$A/rtl/asic_dw_slice.sv $A/rtl/asic_monarch.sv $A/rtl/asic_rest.sv $tree/rtl/surface/conv_layer_rest.sv $HERE/asic_layer_split.sv"
else
  top="$A/rtl/asic_layer.sv"
fi
verilator --binary --timing -O3 -j "${NUM_CORES:-8}" -Wno-fatal -Wno-lint -Wno-style \
  $defs -DASIC_LAYER=${CASCADE_ASIC_LAYER:-8} -GH="$h" --top-module tb_layer_gl --Mdir "$out/obj" -o Vtb \
  $files $top "$HERE/tb_layer_gl.sv" > "$out/build.log" 2>&1 || { tail -40 "$out/build.log"; exit 1; }
"$out/obj/Vtb" +PROBE="$probe" | tee "$out/sim.log"
grep -q '^PASS' "$out/sim.log"
