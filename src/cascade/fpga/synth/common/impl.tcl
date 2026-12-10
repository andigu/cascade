# impl.tcl — place and route one chip of a decoder from its synthesis checkpoint.
#
#   python -m cascade.fpga.flow tasks <build> --stage place|route > impl.tasks
#   sbatch scripts/slurm/vivado.sbatch impl.tasks
#
# Environment (cascade.fpga.flow writes it from the chip's entry of builds.json):
#   CASCADE_DESIGN, CASCADE_GEN_DIR, CASCADE_PART  as synth.tcl;
#       CASCADE_GEN_DIR holds the chip's floorplan data
#   CASCADE_STAGE  place, route or all (place, then route in one session)
#   CASCADE_SYNTH_DCP  the synthesis checkpoint (place and all)
#   CASCADE_PLACED_FROM  the work directory of the place stage (route; default
#       CASCADE_FPGA_WORK)
#   CASCADE_ROUTE_PERIOD, CASCADE_PLACE_UNCERTAINTY  the clock of placement:
#       CASCADE_ROUTE_PERIOD with CASCADE_PLACE_UNCERTAINTY of extra setup
#       uncertainty, which the place stage removes before it writes placed.dcp
#   CASCADE_OPT_DESIGN  1: opt_design before the floorplan (the 1% DSP guard
#       applies)
#   CASCADE_UNLOCK_EXTRA, CASCADE_FORCE_REPL  comma-separated register name
#       patterns: clear their DONT_TOUCH before the placed phys_opt_design;
#       replicate the output nets of CASCADE_FORCE_REPL after retiming
#   CASCADE_PLACED_PHYSOPT  place (default): the placed phys_opt_design runs in
#       the place stage; route: the route stage opens placed.dcp and runs it
#       with its own environment (CASCADE_UNLOCK_EXTRA, CASCADE_FORCE_REPL,
#       CASCADE_PLACE_UNCERTAINTY)
#   CASCADE_ROUTE_UNCERTAINTY  extra setup uncertainty of route_design and the
#       post-route phys_opt_design; removed before the hold repair and the
#       reports
#   CASCADE_POST_ROUTE_PHYSOPT  always (default) or failing: the post-route
#       phys_opt_design runs always, or only when the route misses the period
# Checkpoints in CASCADE_FPGA_WORK: placed.dcp (after place_design),
# placed_physopt.dcp, routed_pre_physopt.dcp, routed.dcp; reports placed_*.rpt,
# routed_*.rpt.
# A preempted route stage resumes: with the same settings (impl_stamp.txt) it
# opens routed_pre_physopt.dcp when it exists.
# Every stage runs checks.tcl: the structural checks of the design (the synth
# entries on the opened synth checkpoint, the always entries after placement
# and routing), the floorplan counts and locations, the clock buffers (no BUFG*
# cell, no CLOCK_ROOT on clk) and, after routing, ROUTED_FULLY and no Route
# 35-4582 message. BB writes slr_map.txt (placed cells per SLR and block).
source [file join [file dirname [info script]] common.tcl]
source $root/synth/common/checks.tcl
# The floorplan procs; fp_apply below applies the data.
source $root/synth/common/floorplan.tcl
fp_reload

set stage [env_or_default CASCADE_STAGE all]
if {$stage ni {place route all}} { error "CASCADE_STAGE must be place, route or all, found '$stage'" }
foreach v {CASCADE_ROUTE_PERIOD CASCADE_PLACE_UNCERTAINTY} {
  if {[env_or_default $v ""] eq ""} { error "impl.tcl needs $v" }
}
set route_period $::env(CASCADE_ROUTE_PERIOD)
set place_uncertainty $::env(CASCADE_PLACE_UNCERTAINTY)
set route_uncertainty [env_or_default CASCADE_ROUTE_UNCERTAINTY 0]
set placed_physopt [env_or_default CASCADE_PLACED_PHYSOPT place]
set post_route_physopt [env_or_default CASCADE_POST_ROUTE_PHYSOPT always]
if {$placed_physopt ni {place route}} { error "CASCADE_PLACED_PHYSOPT must be place or route" }
if {$post_route_physopt ni {always failing}} { error "CASCADE_POST_ROUTE_PHYSOPT must be always or failing" }
set unlock_extra [split [env_or_default CASCADE_UNLOCK_EXTRA ""] ,]
set force_repl [split [env_or_default CASCADE_FORCE_REPL ""] ,]
cd $work

proc impl_wns {} { return [get_property SLACK [lindex [get_timing_paths -setup -max_paths 1] 0]] }
proc impl_clock {period uncertainty} {
  create_clock -name clk -period $period [get_ports clk]
  set_clock_uncertainty -setup $uncertainty [get_clocks clk]
}
proc impl_regs {patterns} {
  if {[llength $patterns] == 0} { return {} }
  set terms {}
  foreach p $patterns { lappend terms "NAME =~ $p" }
  return [get_cells -hierarchical -quiet -filter "IS_SEQUENTIAL && ([join $terms { || }])"]
}
proc impl_out_nets {regs} {
  if {[llength $regs] == 0} { return {} }
  return [get_nets -quiet -of_objects [get_pins -quiet -of_objects $regs -filter {DIRECTION == OUT}]]
}

# The placed phys_opt_design: CASCADE_UNLOCK_EXTRA, retiming (the only optimization
# that moves registers inside the da4ml Monarch cores), CASCADE_FORCE_REPL, then
# AggressiveExplore.
proc impl_placed_physopt {} {
  set extra [impl_regs $::unlock_extra]
  if {[llength $extra] > 0} {
    set_property DONT_TOUCH false $extra
    set_property DONT_TOUCH false [impl_out_nets $extra]
    puts "==== impl: CASCADE_UNLOCK_EXTRA cleared DONT_TOUCH on [llength $extra] registers ===="
  }
  phys_opt_design -retime
  set repl [impl_out_nets [impl_regs $::force_repl]]
  if {[llength $repl] > 0} {
    puts "==== impl: CASCADE_FORCE_REPL replicating [llength $repl] nets ===="
    phys_opt_design -force_replication_on_nets $repl
  }
  phys_opt_design -directive AggressiveExplore
  write_checkpoint -force $::work/placed_physopt.dcp
}

if {$stage in {place all}} {
  open_checkpoint [env_or_default CASCADE_SYNTH_DCP $work/synth.dcp]
  fp_check_design "opened synth checkpoint" synth
  if {[env_or_default CASCADE_OPT_DESIGN 0]} {
    # No clock buffer on clk (an ideal clock, as every chip): opt_design runs
    # its phases without BUFG insertion. It must not sweep real logic: fail
    # if it removes more than 1% of the DSPs.
    set_property CLOCK_BUFFER_TYPE NONE [get_nets -of_objects [get_ports clk]]
    set dsp_before [llength [get_cells -hierarchical -filter {REF_NAME == DSP58 || REF_NAME == DSPFP32}]]
    opt_design -retarget -propconst -sweep -shift_register_opt
    set dsp_after [llength [get_cells -hierarchical -filter {REF_NAME == DSP58 || REF_NAME == DSPFP32}]]
    puts "==== impl: opt_design kept $dsp_after of $dsp_before DSPs ===="
    if {$dsp_after < 0.99 * $dsp_before} { error "opt_design removed [expr {$dsp_before - $dsp_after}] of $dsp_before DSPs" }
  }
  fp_apply $::fp
  fp_check_floorplan "floorplan"
  # Clear DONT_TOUCH on the control fanout registers of the floorplan data, so
  # that phys_opt_design can replicate them.
  fp_unlock
  impl_clock $route_period $place_uncertainty
  place_design
  write_checkpoint -force $work/placed.dcp
  if {$placed_physopt eq "place"} { impl_placed_physopt }
  set_clock_uncertainty -setup 0 [get_clocks clk]
  report_utilization -slr -file $work/placed_util.rpt
  report_timing_summary -max_paths 10 -file $work/placed_timing.rpt
  fp_check_design "after placement" placed
  fp_check_placed "after placement"
  fp_slr_report $work/slr_map.txt
  puts "==== PLACED [dict get $::fp design] [dict get $::fp part]: WNS [impl_wns] ns at $route_period ns ===="
}

if {$stage in {route all}} {
  set from [env_or_default CASCADE_PLACED_FROM $work]
  set stamp "route_period=$route_period place_uncertainty=$place_uncertainty route_uncertainty=$route_uncertainty\
 placed_from=$from unlock_extra=[env_or_default CASCADE_UNLOCK_EXTRA ""] force_repl=[env_or_default CASCADE_FORCE_REPL ""]\
 placed_physopt=$placed_physopt post_route_physopt=$post_route_physopt"
  set resume 0
  if {[file exists $work/impl_stamp.txt] && [file exists $work/routed_pre_physopt.dcp]} {
    set f [open $work/impl_stamp.txt]; set old [string trim [read $f]]; close $f
    set resume [expr {$old eq $stamp}]
  }
  set f [open $work/impl_stamp.txt w]; puts $f $stamp; close $f
  if {$resume} {
    puts "==== impl: resuming from routed_pre_physopt.dcp ===="
    open_checkpoint $work/routed_pre_physopt.dcp
  } else {
    if {$stage eq "route"} {
      if {$placed_physopt eq "route"} {
        open_checkpoint $from/placed.dcp
        impl_clock $route_period $place_uncertainty
        impl_placed_physopt
      } else {
        open_checkpoint $from/placed_physopt.dcp
      }
      # The checkpoint keeps the clock of its stage: CASCADE_ROUTE_PERIOD replaces it.
      impl_clock $route_period 0
    }
    set_clock_uncertainty -setup $route_uncertainty [get_clocks clk]
    route_design -directive AggressiveExplore
    write_checkpoint -force $work/routed_pre_physopt.dcp
  }
  set_clock_uncertainty -setup $route_uncertainty [get_clocks clk]
  puts "==== impl: after route_design WNS [impl_wns] ns ===="
  if {$post_route_physopt eq "always" || [impl_wns] < 0} {
    phys_opt_design -directive AggressiveExplore
  }
  set_clock_uncertainty -setup 0 [get_clocks clk]
  # At most three -hold_fix passes.
  for {set pass 0} {$pass < 3} {incr pass} {
    set hold [get_timing_paths -quiet -hold -max_paths 1]
    if {[llength $hold] == 0 || [get_property SLACK [lindex $hold 0]] >= 0.0} { break }
    puts "==== impl: hold repair pass [expr {$pass + 1}] ===="
    phys_opt_design -hold_fix
  }
  write_checkpoint -force $work/routed.dcp
  report_route_status -file $work/route_status.rpt
  report_utilization -slr -file $work/routed_util.rpt
  foreach pb [get_pblocks -quiet] {
    report_utilization -pblocks $pb -file $work/routed_util_[get_property NAME $pb].rpt
  }
  report_timing_summary -max_paths 10 -file $work/routed_timing.rpt
  report_timing -inter_slr data_crossing -max_paths 50 -file $work/routed_timing_inter_slr.rpt
  fp_check_design "after routing" placed
  fp_check_routed "after routing"
  set wns [impl_wns]
  set hold [get_timing_paths -quiet -hold -max_paths 1]
  set whs [expr {[llength $hold] ? [get_property SLACK [lindex $hold 0]] : "none"}]
  puts "==== ROUTED [dict get $::fp design] [dict get $::fp part]: WNS=$wns ns WHS=$whs ns Fmax=[fmax_mhz $wns] MHz ===="
  if {$whs ne "none" && $whs < 0.0} { error "routed design has a hold violation: WHS=$whs ns" }
}
