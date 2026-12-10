# color_common.tcl — paths and the two-FPGA parts of the color decoder. synth.tcl
# sources it after common.tcl. The generated directory defaults to BUILD/gen/color.

set generated [file normalize [env_or_default CASCADE_GEN_DIR $build/gen/color]]
if {![file exists $generated/manifest.json]} {
  error "$generated is missing; run `python -m cascade.fpga.gen color` first"
}
if {[file mtime $generated/manifest.json] < [file mtime $root/gen/color.py]} {
  error "$generated is older than fpga/gen/color.py; rerun `python -m cascade.fpga.gen color`"
}

# Two FPGAs. A package with PARAM_SPLIT_LAYER below PARAM_NUM_LAYERS (`python -m
# cascade.fpga.gen color --split K`) builds as two parts.
# CASCADE_PART picks one: a holds the controller, the embedding and layers
# 0 to K - 1; b holds layers K to L - 1, the head and the tail.
proc split_layer {} {
  if {[catch {package_int PARAM_SPLIT_LAYER} k]} { return [num_layers] }
  return $k
}
set color_part $chip_part
if {([split_layer] < [num_layers]) != ($color_part ne "")} {
  error "CASCADE_PART must be a or b for a split package, and unset otherwise (split [split_layer], CASCADE_PART '$color_part')"
}
# The trunk layers of this FPGA: layer_lo to layer_hi - 1.
proc layer_lo {} { return [expr {$::color_part eq "b" ? [split_layer] : 0}] }
proc layer_hi {} { return [expr {$::color_part eq "a" ? [split_layer] : [num_layers]}] }
