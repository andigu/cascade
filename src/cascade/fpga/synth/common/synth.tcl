# synth.tcl — synthesize one chip of a decoder out of context and check the result.
#
#   python -m cascade.fpga.flow tasks <build> --stage synth > synth.tasks
#   sbatch scripts/slurm/vivado.sbatch synth.tasks
#
# Environment (cascade.fpga.flow writes it from the chip's entry of builds.json):
#   CASCADE_DESIGN  surface, color or bb
#   CASCADE_GEN_DIR  the generator output of the build (default
#       BUILD/gen/surface, gen/color or gen/bb)
#   CASCADE_PART  a or b: the chip of a two-FPGA build; unset for one FPGA
#   CASCADE_SYNTH_PERIOD, CASCADE_ROUTE_PERIOD, CASCADE_PLACE_UNCERTAINTY
#       clock settings in ns
#
# The script reads the sources (common.tcl `design_sources`), creates the FP
# IPs (common.tcl create_fp_ips), sets the defines, the top and its generics,
# runs synth_design, and writes into CASCADE_FPGA_WORK:
#   synth.dcp  the checkpoint that place and route read
#   the utilization (flat and by hierarchy) and the timing summary
# It then runs the structural checks of the design, which fail the run if
# synthesis changed the intended hardware: for surface and color, the checks
# of the generator's floorplan data (checks.tcl fp_check_design).
source [file join [file dirname [info script]] common.tcl]

set design [env_or_default CASCADE_DESIGN ""]
switch -- $design {
  surface {
    source $root/synth/surface/surface_common.tcl
    check_surface_part
    set top decoder_top
  }
  color {
    source $root/synth/color/color_common.tcl
    set top color_top
  }
  bb {
    set generated [file normalize [env_or_default CASCADE_GEN_DIR $build/gen/bb]]
    set top bb_top
  }
  default { error "CASCADE_DESIGN must be surface, color or bb, found '$design'" }
}
if {![file exists $generated/manifest.json]} {
  error "$generated is missing; run `python -m cascade.fpga.flow gen <build>` first"
}

# The defines and the generics of the top.
set defines [list FP_DSP_IP SYNTHESIS]
set generics {}
switch -- $design {
  surface {
    # A part of a split package: decoder_top LAYER_LO, LAYER_HI.
    if {$surface_part ne ""} {
      set generics "LAYER_LO=[layer_lo] LAYER_HI=[layer_hi]"
      puts "==== surface synth: part $surface_part, layers [layer_lo] to [expr {[layer_hi] - 1}] ===="
    }
  }
  color {
    if {$color_part ne ""} {
      set generics "LAYER_LO=[layer_lo] LAYER_HI=[layer_hi]"
      puts "==== color synth: part $color_part, layers [layer_lo] to [expr {[layer_hi] - 1}] ===="
    }
  }
  bb {
    # ROUND_CYCLES of bb_top: the fewest cycles between frame starts, which
    # sizes the tail (144 in every final build). A split K builds half-steps
    # 0 to K - 1 on part a and the rest on part b.
    set round_cycles [manifest_value round_cycles]
    if {$round_cycles eq "null" || $round_cycles eq ""} {
      error "$generated was generated without --round-cycles"
    }
    set split [manifest_value split]
    if {$split eq "null"} { set split "" }
    if {($split eq "") != ($chip_part eq "") || $chip_part ni {"" a b}} {
      error "CASCADE_PART must be a or b for a split build, and unset otherwise (split '$split', CASCADE_PART '$chip_part')"
    }
    set generics "ROUND_CYCLES=$round_cycles"
    if {$chip_part eq "a"} { append generics " STEP_HI=$split" }
    if {$chip_part eq "b"} { append generics " STEP_LO=$split" }
    puts "==== bb synth: generics $generics ===="
  }
}

# Vivado writes .Xil scratch files into the current directory.
cd $work
create_project -force synth $work/synth_project -part $part
load_clocks
create_fp_ips
add_files -norecurse [design_sources $design]
add_files -fileset constrs_1 -norecurse [clock_xdc $synth_period]
set_property verilog_define $defines [get_filesets sources_1]
set_property top $top [get_filesets sources_1]
if {$generics ne ""} { set_property generic $generics [get_filesets sources_1] }
update_compile_order -fileset sources_1

synth_design -top $top -part $part -mode out_of_context

# Save the checkpoint before the slow queries below.
write_checkpoint -force $work/synth.dcp
report_utilization -file $work/synth_util.rpt
if {$design eq "bb"} {
  report_utilization -hierarchical -hierarchical_depth 3 -file $work/synth_util_hier.rpt
} else {
  report_utilization -hierarchical -file $work/synth_util_hier.rpt
}
report_timing_summary -max_paths [expr {$design eq "surface" ? 1 : 10}] -file $work/synth_timing.rpt

set wns [get_property SLACK [lindex [get_timing_paths -setup -max_paths 1] 0]]
if {$design ne "bb"} {
  # The structural checks of the floorplan data (checks.tcl fp_check_design),
  # which the place stage repeats on the opened checkpoint.
  source $root/synth/common/checks.tcl
  source $root/synth/common/floorplan.tcl
  fp_reload
  fp_check_design "after synth_design" synth
}
switch -- $design {
  surface - color {
    puts "==== SYNTH $top: WNS=$wns ns at $synth_period ns, estimated Fmax=[fmax_mhz $wns] MHz ===="
  }
  bb {
    set dsp58 [llength [get_cells -hierarchical -filter {REF_NAME == DSP58}]]
    set dspfp [llength [get_cells -hierarchical -filter {REF_NAME == DSPFP32}]]
    puts "==== bb synth: DSP58 $dsp58, DSPFP32 $dspfp, WNS $wns ns, Fmax [format %.1f [fmax_mhz $wns]] MHz ===="
  }
}
puts "     reports and checkpoint: $work/synth*"
