#!/bin/bash
# run_gl.sh <out dir> <probe file> <netlist>=<module> ...: gate-level
# replay of layer CASCADE_ASIC_LAYER (default 8) on Verilator (tb_layer_gl.sv).
#
# Each argument <netlist>=<module> is a netlist (ORFS 1_2_yosys.v or 6_final.v)
# and the name that asic_layer_split.sv expects for it: asic_rest_gl,
# asic_dw_slice_c<C0>_gl or asic_monarch_gl. rename_modules.py gives the top
# module that name and prefixes the other modules of the netlist with it. The
# blocks without a netlist stay RTL (CASCADE_ASIC_TREE, the port.sh output). A
# single pair <netlist>=asic_layer simulates a whole-layer netlist instead.
# The channel count of the testbench comes from the generated package of
# CASCADE_ASIC_TREE.
# CASCADE_LIBDIR holds the ASAP7 Liberty files (TT corner, RVT); lib2v.py writes
# zero-delay models of the cells that the netlists use, and fakeram_model.v
# models the memory macro. NUM_CORES sets the threads of the Verilator build.
set -euo pipefail
out=$1; probe=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
A=$HERE/..
CASCADE_LIBDIR=${CASCADE_LIBDIR:?set CASCADE_LIBDIR}
PY=${CASCADE_PYTHON:-python3}
mkdir -p "$out/net"
nets=(); defs=()
for pair in "$@"; do
  net=${pair%%=*}; mod=${pair##*=}
  top=${mod%_gl}; top=${top%_c[0-9]*}
  $PY "$HERE/rename_modules.py" "$net" "$out/net/$mod.v" --top "$top" --name "$mod"
  nets+=("$out/net/$mod.v")
  case $mod in
    asic_rest_gl) defs+=(-DGL_REST) ;;
    asic_monarch_gl) defs+=(-DGL_MONO) ;;
    asic_dw_slice_c*_gl) c=${mod#asic_dw_slice_c}; defs+=(-DGL_DW${c%_gl}) ;;
  esac
done
cat "${nets[@]}" | grep -oE '^\s*[A-Za-z0-9_]+_ASAP7_75t_[A-Z]+\s' | tr -d ' ' | sort -u > "$out/cells.txt"
echo "$(wc -l < "$out/cells.txt") cell types"
$PY "$HERE/lib2v.py" --only "$out/cells.txt" --out "$out/cells.v" \
  "$CASCADE_LIBDIR"/asap7sc7p5t_*_RVT_TT_*.lib* "$CASCADE_LIBDIR"/asap7sc7p5t_DFFHQN*_RVT_TT_nldm_FAKE.lib
tree=${CASCADE_ASIC_TREE:?set CASCADE_ASIC_TREE}
h=$(sed -n 's/.*localparam int PARAM_CHANNELS = \([0-9]*\);.*/\1/p' "$tree/generated/decoder_params_pkg.sv")
rtl=()
if [ $# -eq 1 ] && [ "${1##*=}" = asic_layer ]; then
  :
else
  rtl=($(grep -v -e '/asic_layer.sv$' "$tree/synth.f") "$A/rtl/asic_dw_slice.sv" "$A/rtl/asic_monarch.sv"
       "$A/rtl/asic_rest.sv" "$tree/rtl/surface/conv_layer_rest.sv" "$HERE/asic_layer_split.sv")
  defs+=($(sed 's/^/-D/' "$tree/defines.txt") -DASIC_LAYER=${CASCADE_ASIC_LAYER:-8})
fi
verilator --binary --timing -O1 -j "${NUM_CORES:-8}" -Wno-fatal -Wno-lint -Wno-style \
  -Wno-MULTIDRIVEN -Wno-UNOPTFLAT "${defs[@]}" -GH="$h" --top-module tb_layer_gl \
  --Mdir "$out/obj" -o Vtb "$out/cells.v" "$HERE/fakeram_model.v" "${nets[@]}" \
  "${rtl[@]}" "$HERE/tb_layer_gl.sv" \
  > "$out/build.log" 2>&1 || { tail -40 "$out/build.log"; exit 1; }
"$out/obj/Vtb" +PROBE="$probe" | tee "$out/sim.log"
grep -q '^PASS' "$out/sim.log"
