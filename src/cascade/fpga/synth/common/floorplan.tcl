# floorplan.tcl — apply the floorplan data of one chip to the open synthesized design.
#
# The generator writes the data (fpga/gen/floorplan.py): floorplan.json for a
# build on one FPGA, floorplan_a.json and floorplan_b.json for a build on two.
# The file of a chip is that of CASCADE_PART in CASCADE_GEN_DIR (common.tcl
# `generated` and `chip_part`). fp_reload (checks.tcl) loads it into ::fp, and
# fp_apply:
#   1. creates the Pblocks (a whole SLR, or one clock-region row at an SLR
#      edge, optionally one column group of that row);
#   2. evaluates the cell queries (sets) in order and adds each set's cells
#      to its Pblock;
#   3. adds every top-level primitive that no set claimed to the Pblock of
#      the first leftover rule that matches its name, else the default;
#   4. sets USER_CROSSING_SLR on the output net of each crossing register and
#      USER_SLL_REG on the SLL registers.
# fp_unlock clears DONT_TOUCH on the unlock list; the place stage calls it.
# checks.tcl checks the counts (fp_check_floorplan).

package require json

# The floorplan file of this chip.
proc fp_default_file {} {
  return $::generated/floorplan[expr {$::chip_part eq "" ? "" : "_$::chip_part"}].json
}

proc fp_load {path} {
  set f [open $path]
  set text [read $f]
  close $f
  set data [json::json2dict $text]
  if {[dict get $data schema] != 1} { error "floorplan: $path has schema [dict get $data schema], expected 1" }
  return $data
}

# Escape a cell name for a glob pattern.
proc fp_glob_quote {name} { return [string map {[ \\[ ] \\] * \\* ? \\?} $name] }

# The cells of query q (fpga/gen/floorplan.py lists the kinds).
proc fp_cells {id q} {
  if {[dict exists $q guard] && [llength [get_cells -quiet [dict get $q guard]]] == 0} { return {} }
  set kind [dict get $q kind]
  switch -- $kind {
    region {
      set roots [get_cells -quiet -regexp [dict get $q root]]
      if {[llength $roots] > 1} { error "floorplan $id: [llength $roots] roots match [dict get $q root]" }
      if {[llength $roots] == 1} { return $roots }
      set leaves [get_cells -hierarchical -quiet -regexp -filter {IS_PRIMITIVE} [dict get $q leaves]]
      if {[llength $leaves] == 0} { error "floorplan $id: no root or primitives ([dict get $q root])" }
      puts "     flattened region $id: [llength $leaves] primitives"
      return $leaves
    }
    one {
      if {[dict exists $q re]} {
        set cells [get_cells -quiet -regexp [dict get $q re]]
      } else {
        set cells [get_cells -quiet [dict get $q glob]]
      }
      if {[llength $cells] != 1} { error "floorplan $id: expected one cell, found [llength $cells]" }
      return $cells
    }
    re { return [get_cells -quiet -regexp [dict get $q re]] }
    re_hier { return [get_cells -hierarchical -quiet -regexp [dict get $q re]] }
    re_hier_prim { return [get_cells -hierarchical -quiet -regexp -filter {IS_PRIMITIVE} [dict get $q re]] }
    re_hier_seq { return [get_cells -hierarchical -quiet -regexp -filter {IS_SEQUENTIAL} [dict get $q re]] }
    re_prim { return [get_cells -quiet -regexp -filter {IS_PRIMITIVE} [dict get $q re]] }
    fdre {
      set cells {}
      foreach g [dict get $q globs] {
        lappend cells {*}[get_cells -hierarchical -quiet -filter "REF_NAME == FDRE && NAME =~ $g"]
      }
      return $cells
    }
    prim_glob { return [get_cells -hierarchical -quiet -filter "IS_PRIMITIVE && NAME =~ [dict get $q glob]"] }
    glob {
      set cells [get_cells -quiet [dict get $q globs]]
      if {[llength $cells] == 0} { error "floorplan $id: no cells for [dict get $q globs]" }
      return $cells
    }
    cells { return [get_cells -quiet [dict get $q glob]] }
    filter { return [get_cells -hierarchical -quiet -filter [dict get $q f]] }
    bits {
      set regs {}
      foreach c [get_cells -quiet [dict get $q glob]] {
        regexp {\[(\d+)\]$} $c -> b
        lappend regs [list $b $c]
      }
      set regs [lsort -integer -index 0 $regs]
      set n [llength $regs]
      if {$n == 0} { error "floorplan $id: no cells for [dict get $q glob]" }
      set g [dict get $q group]
      set k [dict get $q of]
      return [get_cells [lmap r [lrange $regs [expr {$g * $n / $k}] [expr {($g + 1) * $n / $k - 1}]] {lindex $r 1}]]
    }
    default { error "floorplan $id: unknown query kind $kind" }
  }
}

# The clock-region range of a Pblock row: the edge row of SLR `slr` toward
# SLR `toward`, all columns or column group g of k.
proc fp_row_range {slr toward cols} {
  set rows [lsort -integer -unique [get_property ROW_INDEX [get_clock_regions -of_objects [get_slrs SLR$slr]]]]
  set row [expr {$toward < $slr ? [lindex $rows 0] : [lindex $rows end]}]
  set crs [get_clock_regions -of_objects [get_slrs SLR$slr] -filter "ROW_INDEX == $row"]
  set cs [lsort -integer [get_property COLUMN_INDEX $crs]]
  if {[llength $cols] == 0} {
    set c0 [lindex $cs 0]
    set c1 [lindex $cs end]
  } else {
    lassign $cols g k
    set n [llength $cs]
    set c0 [lindex $cs [expr {$g * $n / $k}]]
    set c1 [lindex $cs [expr {($g + 1) * $n / $k - 1}]]
  }
  return "CLOCKREGION_X${c0}Y$row:CLOCKREGION_X${c1}Y$row"
}

proc fp_apply {data} {
  set_param tcl.collectionResultDisplayLimit 0
  set ::fp $data
  set ::fp_sizes [dict create]
  # Cell lists stay in arrays filled by lappend: a Tcl dict turns Vivado
  # objects into plain names.
  array unset ::fp_set
  array unset ::fp_list
  set declared {}
  foreach p [dict get $data pblocks] {
    set name [dict get $p name]
    if {[llength [get_pblocks -quiet $name]] != 0} { delete_pblocks [get_pblocks $name] }
    create_pblock $name
    if {[dict exists $p soft]} { set_property IS_SOFT [dict get $p soft] [get_pblocks $name] }
    if {[dict exists $p row_toward]} {
      set cols [expr {[dict exists $p cols] ? [dict get $p cols] : {}}]
      resize_pblock [get_pblocks $name] -add [fp_row_range [dict get $p slr] [dict get $p row_toward] $cols]
    } else {
      resize_pblock [get_pblocks $name] -add SLR[dict get $p slr]
    }
    lappend declared $name
  }
  set claimed [dict create]
  foreach s [dict get $data sets] {
    set id [dict get $s id]
    set q [dict get $s q]
    if {[dict get $q kind] eq "children"} {
      set roots [get_cells -quiet -regexp [dict get $q root]]
      if {[llength $roots] != 1} { error "floorplan $id: expected one preserved root, found [llength $roots]" }
      current_instance $roots
      set children [get_cells -quiet *]
      current_instance
      set got [dict create]
      foreach child $children {
        set name [get_property NAME $child]
        if {[string match [dict get $q skip] $name]} continue
        set pb [dict get $q default]
        foreach rule [dict get $q rules] {
          if {[regexp [lindex $rule 0] $name]} { set pb [lindex $rule 1]; break }
        }
        lappend ::fp_list($pb) $child
        dict set claimed $child 1
        dict incr got $pb
      }
      foreach pb [dict get $q require] {
        if {![dict exists $got $pb]} { error "floorplan $id: no child in $pb ($got)" }
      }
      puts "     $id: $got"
      dict set ::fp_sizes $id [llength $children]
      continue
    }
    set ::fp_set($id) [fp_cells $id $q]
    dict set ::fp_sizes $id [llength $::fp_set($id)]
    set pb [dict get $s pblock]
    if {$pb ne "null"} {
      foreach c $::fp_set($id) {
        lappend ::fp_list($pb) $c
        dict set claimed $c 1
      }
    }
  }
  set left [dict create]
  if {[dict get $data leftover] ne "null"} {
    set rules [dict get $data leftover rules]
    set default [dict get $data leftover default]
    foreach cell [get_cells -quiet -filter {IS_PRIMITIVE}] {
      if {[dict exists $claimed $cell]} continue
      set pb $default
      foreach rule $rules {
        if {[regexp [lindex $rule 0] $cell]} { set pb [lindex $rule 1]; break }
      }
      lappend ::fp_list($pb) $cell
      dict incr left $pb
    }
  }
  foreach pb $declared {
    if {[info exists ::fp_list($pb)]} { add_cells_to_pblock [get_pblocks $pb] $::fp_list($pb) }
  }
  set ::fp_crossing_nets 0
  if {[dict get $data crossing] ne "null"} {
    set nets {}
    foreach id [dict get $data crossing sets] {
      if {[llength $::fp_set($id)] == 0} continue
      foreach cell [get_cells $::fp_set($id)] {
        set n [get_nets -quiet -of_objects [get_pins -quiet -of_objects $cell -filter {DIRECTION == OUT}]]
        if {[llength $n] != 1} { error "floorplan: crossing register $cell has [llength $n] output nets: $n" }
        lappend nets [lindex $n 0]
      }
    }
    set nets [lsort -unique $nets]
    set ::fp_crossing_nets [llength $nets]
    if {[llength $nets] > 0} { set_property USER_CROSSING_SLR TRUE $nets }
  }
  set sll {}
  foreach id [dict get $data sll] { lappend sll {*}$::fp_set($id) }
  if {[llength $sll] > 0} { set_property USER_SLL_REG TRUE [get_cells $sll] }
  set per {}
  foreach pb $declared {
    lappend per "$pb [expr {[info exists ::fp_list($pb)] ? [llength $::fp_list($pb)] : 0}]"
  }
  puts "==== floorplan [dict get $data design] [dict get $data part]: assigned objects [join $per {, }];\
 leftover primitives $left; USER_SLL_REG on [llength $sll]; USER_CROSSING_SLR on $::fp_crossing_nets nets ===="
}

# Clear DONT_TOUCH on the registers of the unlock list and on their output nets,
# so that phys_opt_design can replicate them.
proc fp_unlock {} {
  set patterns [dict get $::fp unlock]
  if {[llength $patterns] == 0} return
  set terms {}
  foreach p $patterns { lappend terms "NAME =~ $p" }
  set regs [get_cells -hierarchical -quiet -filter "IS_SEQUENTIAL && ([join $terms { || }])"]
  if {[llength $regs] == 0} return
  set_property DONT_TOUCH false $regs
  set_property DONT_TOUCH false [get_nets -quiet -of_objects [get_pins -quiet -of_objects $regs -filter {DIRECTION == OUT}]]
  puts "==== floorplan: cleared DONT_TOUCH on [llength $regs] registers ===="
}
