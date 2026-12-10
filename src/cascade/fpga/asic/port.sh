#!/usr/bin/env bash
# port.sh: build the ASIC source tree of a surface decoder.
#
#   bash port.sh <generated> <out>
#
# The script copies the RTL of this package (rtl/) and the generated package and
# da4ml cores of <generated> into <out>, then applies the ASIC port:
#   - common/dsp58_dot3.sv: the DSP58 branch moves from SYNTHESIS to
#     VENDOR_DSP58, so Yosys takes the behavioral branch.
#   - common/asic_layer_probe.sv: a probe that records one layer's ports in
#     the cosim. It goes into the simulation list only.
#   - surface/conv_layer_rest.sv: conv_layer without its depthwise and Monarch
#     stages, for the split place and route. It goes into no file list.
# The memories of the temporal buffer are ram_1r1w instances in every build:
# ASIC_FAKERAM selects the macro.
#
# CASCADE_CONST_WEIGHTS=1 defines ASIC_CONST_WEIGHTS in
# surface/depthwise_conv.sv: each depthwise channel is an asic_dw_channel, whose
# stages take the X and Z kernels as constants, with the same latency.
# CASCADE_PIPE=1 (with CASCADE_CONST_WEIGHTS=1) defines ASIC_PIPE, which adds a
# register to each depthwise stage, and installs post_norm_pipe.sv as
# common/post_norm.sv: 2 more clocks per layer.
#
# <out>/rtl is then the simulation tree of the cosim:
#   CASCADE_FPGA_RTL=<out>/rtl python -m cascade.fpga.cosim surface --gen-dir <out>/generated
# <out>/synth.f lists the files of the layer synthesis in the order of
# rtl/common_pkg.f.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
RTL_SRC=$(cd "$HERE/../rtl" && pwd)

# The files of list $2 of the RTL directory $1, as paths under $1.
flist() { sed -e 's,//.*,,' -e 's/[[:space:]]*$//' -e '/^$/d' "$1/$2" | sed "s,^,$1/,"; }
# Edit file $2 in place with the sed script $1 (BSD and GNU sed differ on -i).
edit() { sed "$1" "$2" > "$2.tmp" && mv "$2.tmp" "$2"; }
# Put a define at the top of a file, so the cosim and the synthesis both see it.
define() { { printf '`define %s\n' "$1"; cat "$2"; } > "$2.tmp" && mv "$2.tmp" "$2"; }

if [ $# -ne 2 ]; then sed -n '2,27p' "$0"; exit 2; fi
gen=$1
mkdir -p "$2"
out=$(cd "$2" && pwd)
rm -rf "$out/rtl" "$out/generated"
cp -R "$RTL_SRC" "$out/rtl"
cp -R "$gen" "$out/generated"
rtl=$out/rtl
asic=$HERE/rtl
grep -q '^`ifdef SYNTHESIS$' "$rtl/common/dsp58_dot3.sv"
edit 's/^`ifdef SYNTHESIS$/`ifdef VENDOR_DSP58/' "$rtl/common/dsp58_dot3.sv"
cp "$HERE/sim/asic_layer_probe.sv" "$rtl/common/asic_layer_probe.sv"
echo common/asic_layer_probe.sv >> "$rtl/surface.f"
if [ "${CASCADE_CONST_WEIGHTS:-0}" = 1 ]; then
  cp "$asic/asic_dw_channel.sv" "$asic/asic_dot3_const.sv" "$rtl/common/"
  printf '%s\n' common/asic_dot3_const.sv common/asic_dw_channel.sv >> "$rtl/surface.f"
  define ASIC_CONST_WEIGHTS "$rtl/surface/depthwise_conv.sv"
fi
# CASCADE_PIPE=1: the latency constants follow the two added clocks:
# POST_NORM_LAT (decoder_pkg), the pre-Monarch latency of conv_layer, and the
# layer latency of surface_pkg, which the marker delays and the cosim drain
# read.
if [ "${CASCADE_PIPE:-0}" = 1 ]; then
  define ASIC_PIPE "$rtl/common/asic_dw_channel.sv"
  define ASIC_PIPE "$rtl/common/asic_dot3_const.sv"
  cp "$asic/post_norm_pipe.sv" "$rtl/common/post_norm.sv"
  edit 's/localparam int POST_NORM_LAT = 5;/localparam int POST_NORM_LAT = 6;/' "$rtl/common/decoder_pkg.sv"
  edit 's/localparam int PRE_MONARCH_LAT = 22 + GRIDW \/ P + XLAT;/localparam int PRE_MONARCH_LAT = 23 + GRIDW \/ P + XLAT;/' "$rtl/surface/conv_layer.sv"
  edit 's/monarch_core_lat(k) + 22 + POST_NORM_LAT/monarch_core_lat(k) + 23 + POST_NORM_LAT/' "$rtl/surface/surface_pkg.sv"
  grep -q 'localparam int POST_NORM_LAT = 6;' "$rtl/common/decoder_pkg.sv"
  grep -q 'PRE_MONARCH_LAT = 23 + GRIDW / P + XLAT;' "$rtl/surface/conv_layer.sv"
  grep -q 'monarch_core_lat(k) + 23 + POST_NORM_LAT' "$rtl/surface/surface_pkg.sv"
fi
# conv_layer_rest: the ported conv_layer, renamed, whose site-0 depthwise
# (u_dw) and Monarch stage (u_mono) become the split ports (P = 1).
"${CASCADE_PYTHON:-python3}" - "$rtl/surface/conv_layer.sv" "$rtl/surface/conv_layer_rest.sv" <<'PY'
import re, sys
s = open(sys.argv[1]).read()
def sub(pattern, new):
    global s
    s, n = re.subn(pattern, lambda _: new, s, flags=re.M | re.S)
    if n != 1:
        sys.exit(f"conv_layer_rest: {n} matches of {pattern!r}")
sub(r"^module conv_layer import", "module conv_layer_rest import")
sub(r"^endmodule : conv_layer$", "endmodule : conv_layer_rest")
sub(r"^  output logic             valid_out\n\);\n", """  output logic             valid_out,
  // split ports: to and from the depthwise and Monarch blocks (P = 1)
  output logic [H*DWIN_W-1:0] windows_o,
  output logic [LB_VALID_LANES-1:0] v_wa_o,
  output logic             st_dw_o,
  input  logic [PIX_W-1:0] dw_in,
  input  logic             v_dw_in,
  input  logic [H*MONARCH_ACC_W-1:0] pw_in,
  input  logic             v_c_in
);

  initial if (P != 1 || STRADDLE != 0)
    $error("conv_layer_rest: the split ports take one site per clock and no straddle");
""")
sub(r"^  depthwise_conv #\(.*? u_dw \(.*?\);\n", """  // Split: the depthwise stage is the block asic_dw_slice.
  assign windows_o = windows[0 +: H*DWIN_W];
  assign v_wa_o = v_wa;
  assign st_dw_o = logic'(st_dw);
  assign dw_out[0 +: PIX_W] = dw_in;
  assign v_dw = v_dw_in;
""")
sub(r'^  \(\* keep_hierarchy = "yes" \*\)\n  monarch #\(.*? u_mono \(.*?\);\n', """  // Split: the Monarch stage is the block asic_monarch.
  assign pw_out[0 +: H*MONARCH_ACC_W] = pw_in;
  assign v_c = v_c_in;
""")
header = ("// conv_layer_rest.sv: conv_layer without its depthwise and Monarch stages,\n"
          "// for the split place and route (cascade/fpga/asic/README.md). asic/port.sh\n"
          "// writes it from surface/conv_layer.sv.\n")
open(sys.argv[2], "w").write(header + s)
PY
# Synthesis file list, in the order of the file lists: the shared packages,
# the generated package, the shared modules, the surface modules (without
# the probe), the cores, and the whole-layer top.
{
  flist "$rtl" common_pkg.f
  echo "$out/generated/decoder_params_pkg.sv"
  flist "$rtl" common.f
  flist "$rtl" surface.f | grep -v -e '/asic_layer_probe.sv$'
  ls "$out"/generated/cores/*/*.v
  echo "$asic/asic_layer.sv"
} > "$out/synth.f"
# The defines of the ASIC options, for the ORFS configs and the replays.
: > "$out/defines.txt"
if [ "${CASCADE_CONST_WEIGHTS:-0}" = 1 ]; then echo ASIC_CONST_WEIGHTS=1 >> "$out/defines.txt"; fi
if [ "${CASCADE_PIPE:-0}" = 1 ]; then echo ASIC_PIPE=1 >> "$out/defines.txt"; fi
echo "ported tree in $out ($(wc -l < "$out/synth.f") synthesis files)"
