# common.tcl — paths, part, clock settings, and helpers that every Vivado
# script sources.
#
# Environment:
#   CASCADE_BUILD  the build root (default: build in the working directory).
#       BUILD is CASCADE_BUILD/fpga, as cascade.fpga.BUILD: generated files and
#       builds.
#   CASCADE_FPGA_WORK  directory for checkpoints and reports (default:
#       BUILD/vivado)
#   CASCADE_SYNTH_PERIOD, CASCADE_ROUTE_PERIOD  clock periods in ns for
#       synthesis and for placement and routing (required, see load_clocks)
#   CASCADE_PLACE_UNCERTAINTY  extra setup uncertainty in ns for placement and
#       the placed phys_opt_design passes (required). The route scripts remove
#       it before routing. 0 turns it off.
#   CASCADE_DESIGN  surface, color or bb (synth.tcl; cascade.fpga.flow sets it)
#   CASCADE_GEN_DIR  the generator output that the scripts read (default
#       BUILD/gen/<design>)
#   CASCADE_PART  a or b: the chip of a two-FPGA build (cascade.fpga.flow sets
#       it from the chip's `part` in fpga/builds.json). Leave it unset for one
#       FPGA.
#
# Every script targets the VP1802 (xcvp1802-vsva5601-3HP-e-S).

proc env_or_default {name default_value} {
  if {[info exists ::env($name)] && $::env($name) ne ""} {
    return $::env($name)
  }
  return $default_value
}

set root      [file normalize [file join [file dirname [info script]] .. ..]]
set build     [file normalize [file join [env_or_default CASCADE_BUILD build] fpga]]
set generated [file normalize [env_or_default CASCADE_GEN_DIR $build/gen/surface]]
set work      [file normalize [env_or_default CASCADE_FPGA_WORK $build/vivado]]
set part      xcvp1802-vsva5601-3HP-e-S
set chip_part [env_or_default CASCADE_PART ""]
if {$chip_part ni {"" a b}} {
  error "CASCADE_PART must be a, b or unset, found '$chip_part'"
}
set surface_part [expr {[env_or_default CASCADE_DESIGN ""] eq "surface" ? $chip_part : ""}]
file mkdir $work

# Set synth_period, route_period, and place_uncertainty from their environment
# variables (fpga/flow.py sets them from fpga/builds.json). Fail if one is unset.
proc load_clocks {} {
  foreach {var env} {synth_period CASCADE_SYNTH_PERIOD route_period CASCADE_ROUTE_PERIOD place_uncertainty CASCADE_PLACE_UNCERTAINTY} {
    set ::$var [env_or_default $env ""]
    if {[set ::$var] eq ""} {
      error "$var is not set: set $env"
    }
  }
  puts "==== clocks: synthesis $::synth_period ns, route $::route_period ns, place uncertainty $::place_uncertainty ns ===="
}

# Write a constraint file that defines clk with `period` ns; return its path.
proc clock_xdc {period} {
  set path $::work/clk.xdc
  set f [open $path w]
  puts $f "create_clock -name clk -period $period \[get_ports clk\]"
  close $f
  return $path
}

# Fmax follows from the setup WNS and the period of clk.
proc fmax_mhz {wns} {
  set period [get_property PERIOD [get_clocks clk]]
  return [expr {1000.0 / ($period - $wns)}]
}

# The files of a file list (fpga/rtl/*.f): one path per line, relative to
# fpga/rtl; blank lines and // comments are skipped.
proc read_filelist {name} {
  set f [open $::root/rtl/$name]
  set files {}
  foreach line [split [read $f] "\n"] {
    set line [string trim $line]
    if {$line eq "" || [string match //* $line]} { continue }
    lappend files $::root/rtl/$line
  }
  close $f
  return $files
}

# The value of a top-level key of the generator's manifest.json, as JSON text
# (a number, null, or a quoted string); "" when the key is absent.
proc manifest_value {key} {
  set f [open $::generated/manifest.json]
  set text [read $f]
  close $f
  if {![regexp "\n  \"$key\": (\[^,\n\]+)" $text -> value]} { return "" }
  return $value
}

# The sources of a design, in the order of the file lists (fpga/rtl/README.md):
# the shared packages (common_pkg.f), the generated package, the shared RTL
# (common.f), the design's list (<design>.f, its package first), and the
# generated Monarch cores.
proc design_sources {design} {
  if {$design ni {surface color bb}} { error "unknown design '$design'" }
  set g $::generated
  return [concat [read_filelist common_pkg.f] [list $g/decoder_params_pkg.sv] \
    [read_filelist common.f] [read_filelist $design.f] [lsort [glob $g/cores/*/*.v]]]
}

# An integer localparam of the generated package.
proc package_int {name} {
  set f [open $::generated/decoder_params_pkg.sv]
  set text [read $f]
  close $f
  if {![regexp "localparam int $name = (\\d+);" $text -> value]} {
    error "$name not found in $::generated/decoder_params_pkg.sv"
  }
  return $value
}

# Trunk layers L of the package.
proc num_layers {} { return [package_int PARAM_NUM_LAYERS] }

# fp_macc_ip: an FP32 multiply-add on the hardened DSPFP32. fp32_macc_hw
# instantiates it when FP_DSP_IP is defined. The RTL counts FP_LAT cycles per
# multiply-add (fpga/rtl/common/fp32_pkg.sv), so the IP takes C_Latency FP_LAT
# (Maximum_Latency false). Add_Sub_Value Add removes the operation channel
# (C_HAS_OPERATION 0): fp32_macc_hw drives only the a, b and c channels, and
# the NonBlocking IP raises its result valid only when every input channel is
# valid. The proc reads both settings back and fails on any other value.
proc fp_lat {} {
  set f [open $::root/rtl/common/fp32_pkg.sv]
  set text [read $f]
  close $f
  if {![regexp {localparam int FP_LAT = (\d+);} $text -> latency]} {
    error "FP_LAT not found in fpga/rtl/common/fp32_pkg.sv"
  }
  return $latency
}
proc create_fp_ips {} {
  set latency [fp_lat]
  create_ip -name floating_point -vendor xilinx.com -library ip -module_name fp_macc_ip
  set ip [get_ips fp_macc_ip]
  set_property -dict [list \
    CONFIG.Operation_Type {Unfused_Multiply_Add} \
    CONFIG.A_Precision_Type {Single} CONFIG.Result_Precision_Type {Single} \
    CONFIG.C_Mult_Usage {Max_Usage} CONFIG.Flow_Control {NonBlocking} \
    CONFIG.Has_ARESETn {false} CONFIG.Has_RESULT_TREADY {false} \
    CONFIG.Maximum_Latency {false} CONFIG.C_Latency $latency CONFIG.Add_Sub_Value {Add} ] $ip
  set got_latency [get_property CONFIG.C_Latency $ip]
  set got_op [get_property CONFIG.Add_Sub_Value $ip]
  set got_max [get_property CONFIG.Maximum_Latency $ip]
  puts "==== fp_macc_ip: C_Latency $got_latency Add_Sub_Value $got_op Maximum_Latency $got_max ===="
  if {$got_latency != $latency || $got_op ne "Add" || $got_max} {
    error "fp_macc_ip took C_Latency $got_latency, Add_Sub_Value $got_op, Maximum_Latency $got_max;\
           the RTL needs C_Latency $latency and Add_Sub_Value Add"
  }
  set_property GENERATE_SYNTH_CHECKPOINT false [get_files -all fp_macc_ip.xci]
  generate_target synthesis $ip
  # The generated wrapper states the operation channel (C_HAS_OPERATION).
  set seen 0
  foreach f [get_files -quiet -all -of_objects [get_files [get_property IP_FILE $ip]] *fp_macc_ip.vhd] {
    set h [open $f]
    set text [read $h]
    close $h
    foreach {- v} [regexp -all -inline {C_HAS_OPERATION\s*(?:=>|=)\s*(\d)} $text] {
      incr seen
      if {$v != 0} { error "fp_macc_ip has an operation channel (C_HAS_OPERATION $v in $f)" }
    }
  }
  if {!$seen} { error "fp_macc_ip: no generated fp_macc_ip.vhd states C_HAS_OPERATION" }
  puts "==== fp_macc_ip: C_HAS_OPERATION 0 ($seen readbacks) ===="
}
