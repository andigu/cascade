# xsim_units.tcl — the XSIMFP gate: the unit testbenches of every module that
# instantiates fp32_macc_hw, under Vivado xsim on the simulation model of the
# AMD Floating-Point Operator IP.
#
#   CASCADE_FPGA_WORK=<dir> CASCADE_GEN_DIR=<generated dir> \
#     sbatch scripts/slurm/vivado.sbatch src/cascade/fpga/synth/common/xsim_units.tcl
#
# The script creates fp_macc_ip with create_fp_ips (common.tcl), as synthesis
# does. It then runs each testbench below with the defines
# FP_DSP_IP and SYNTHESIS, so fp32_macc_hw instantiates the IP. The RTL reads
# the shape from the generated package.
#
# The IP has no operation channel (create_fp_ips: Add_Sub_Value Add), so the
# script drives nothing but the testbenches. The tables of fp32_lut and the
# weights come from the generated package in CASCADE_GEN_DIR. tb_gru_cell reads
# the vectors of the NumPy integer reference in CASCADE_GEN_DIR/gru_vectors
# (rtl/Makefile); write them first.
#
# The gate passes when every testbench prints PASS: each result is bit- and
# cycle-exact against its reference, and each result valid rises FP_LAT
# cycles after its input valid.
# Each run writes CASCADE_FPGA_WORK/xsim_units/<name>.log, the simulation output.
# The script prints one line per run: the testbench's PASS or FAIL line, and
# then "XSIMFP PASS" or "XSIMFP FAIL". It fails only on a tool error; a FAIL
# line of a testbench is a result.

source [file join [file dirname [info script]] common.tcl]

set runs {
  macc_ip tb_fp32_macc_hw
  dot_tree_ip tb_fp32_dot_tree
  lut_ip tb_fp32_lut
  int_to_fp32_ip tb_int_to_fp32
  linear_readout_ip tb_linear_readout
  gru_gate_lane_ip tb_gru_gate_lane
  gru_cell_ip tb_gru_cell
}
set out $work/xsim_units
file delete -force $out
file mkdir $out

create_project -force xsim_units $out/project -part $part
create_fp_ips
generate_target simulation [get_ips fp_macc_ip]

set rtl $root/rtl
add_files -fileset sim_1 -norecurse [list \
  $rtl/common/decoder_pkg.sv $generated/decoder_params_pkg.sv $rtl/common/fp32_pkg.sv $rtl/surface/surface_pkg.sv \
  $rtl/common/delay_line.sv $rtl/common/fp32_macc_hw.sv \
  $rtl/common/fp32_dot_tree.sv $rtl/common/fp32_lut.sv \
  $rtl/common/int_to_fp32.sv $rtl/common/linear_readout.sv $rtl/common/gru_gate_lane.sv $rtl/common/gru_cell.sv \
  $rtl/tb/tb_fp32_macc_hw.sv $rtl/tb/tb_fp32_dot_tree.sv $rtl/tb/tb_fp32_lut.sv \
  $rtl/tb/tb_int_to_fp32.sv $rtl/tb/tb_linear_readout.sv $rtl/tb/tb_gru_gate_lane.sv \
  $rtl/tb/tb_gru_cell.sv]
set_property -name {xsim.simulate.xsim.more_options} -value "-testplusarg vectors=$generated/gru_vectors" \
  -objects [get_filesets sim_1]
set_property -name {xsim.simulate.runtime} -value {0ns} -objects [get_filesets sim_1]

set summary {}
set defines [list FP_DSP_IP SYNTHESIS]
foreach {name tb} $runs {
  set_property top $tb [get_filesets sim_1]
  set_property top_lib xil_defaultlib [get_filesets sim_1]
  set_property verilog_define $defines [get_filesets sim_1]
  puts "==== xsim run $name: $tb, defines $defines ===="
  launch_simulation -simset sim_1 -mode behavioral
  run all
  close_sim -force
  set log [glob -nocomplain $out/project/xsim_units.sim/sim_1/behav/xsim/simulate.log]
  if {$log eq ""} { error "no simulate.log for run $name" }
  file copy -force $log $out/$name.log
  set f [open $out/$name.log]
  set text [read $f]
  close $f
  set line "no result"
  regexp -line {TB tb_\w+: (PASS|FAIL).*$} $text line
  lappend summary "$name ($tb, $defines): $line"
}
puts "==== xsim_units summary ===="
set pass 1
foreach line $summary {
  puts "  $line"
  if {![regexp {: PASS} $line]} { set pass 0 }
}
puts "==== XSIMFP [expr {$pass ? {PASS} : {FAIL}}] ===="
