# surface_common.tcl — the two-FPGA parts of the surface decoder. synth.tcl
# sources it after common.tcl.
#
# Two FPGAs (CASCADE_PART). Part a holds the controller, the embedding
# and layers 0 .. split_layer-1. Part b holds layers split_layer .. L-1, the
# head and the tail. layer_lo and layer_hi bound the layers of the FPGA that the
# scripts build. The generator's floorplan data (fpga/gen/floorplan.py) holds
# the SLR layout and the expected counts of each part.
proc split_layer {} {
  if {[catch {package_int PARAM_SPLIT_LAYER} layer]} { return [num_layers] }
  return $layer
}
# Fail unless CASCADE_PART fits the package: a or b for a split, unset
# otherwise.
proc check_surface_part {} {
  if {([split_layer] < [num_layers]) != ($::surface_part ne "")} {
    error "CASCADE_PART must be a or b for a split package, and unset otherwise (split layer [split_layer] of [num_layers], CASCADE_PART '$::surface_part')"
  }
}
proc layer_lo {} {
  switch -- $::surface_part { b { return [split_layer] } default { return 0 } }
}
proc layer_hi {} {
  switch -- $::surface_part { a { return [split_layer] } default { return [num_layers] } }
}
