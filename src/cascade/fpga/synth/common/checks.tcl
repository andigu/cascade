# checks.tcl — count checks of a floorplanned design (synthesis and the place stage).
#
# Source floorplan.tcl first: it leaves the applied data in ::fp, the size of
# each cell query in ::fp_sizes and the number of crossing nets in
# ::fp_crossing_nets. fp_check_floorplan fails the run with `tag` unless:
#   - every query with a `count` found that many cells (crossing banks, link
#     and control registers, the preserved marker registers, no escaped
#     top-level state, skip FIFO roots), and every `nonempty` query found one;
#   - the crossing registers drive the expected number of nets;
#   - each Pblock holds its expected DSP58 and DSPFP32 count, and no such DSP
#     sits outside them (`dsp`), or the totals match (`total`);
#   - the frame memories map to the expected RAM style (`frame_ram`).
# It also reports the primitives outside the Pblocks (with a leftover rule).
# The expected values come from the generator (fpga/gen/floorplan.py).

proc fp_dsp_in {type pblock} {
  return [llength [get_cells -hierarchical -quiet -filter "REF_NAME == $type && PBLOCK == $pblock"]]
}

# The frame-memory RAM style: {report error}, error "" when it holds.
proc fp_frame_ram {r} {
  set g [dict get $r glob]
  set block [llength [get_cells -hierarchical -quiet -filter "REF_NAME =~ RAMB* && NAME =~ $g"]]
  set lut [llength [get_cells -hierarchical -quiet -filter "REF_NAME =~ RAM* && REF_NAME !~ RAMB* && NAME =~ $g"]]
  set err ""
  if {[dict get $r style] eq "lut"} {
    if {$block != 0 || $lut == 0} { set err "frame memories are not LUT RAM (RAMB $block, LUTRAM $lut)" }
  } elseif {$lut != 0 || $block < [dict get $r min_block]} {
    set err "frame memories are not block RAM (RAMB $block of at least [dict get $r min_block], LUTRAM $lut)"
  }
  return [list "frame RAMB $block LUTRAM $lut" $err]
}

proc fp_check_floorplan {tag} {
  set errors {}
  foreach s [dict get $::fp sets] {
    set id [dict get $s id]
    set found [dict get $::fp_sizes $id]
    if {[dict exists $s nonempty] && $found == 0} { lappend errors "$id: no cells" }
    set n [dict get $s count]
    if {$n eq "null"} continue
    if {$found != $n} { lappend errors "$id: expected $n cells, found $found" }
  }
  if {[dict get $::fp crossing] ne "null"} {
    set n [dict get $::fp crossing nets]
    if {$::fp_crossing_nets != $n} { lappend errors "crossing nets: expected $n, found $::fp_crossing_nets" }
  }
  set checks [dict get $::fp checks]
  set report {}
  if {[dict exists $checks dsp]} {
    dict for {type per} [dict get $checks dsp] {
      set sum 0
      dict for {pb n} $per {
        set found [fp_dsp_in $type $pb]
        lappend report "$type $pb $found"
        if {$found != $n} { lappend errors "$type in $pb: expected $n, found $found" }
        incr sum $n
      }
      set all [llength [get_cells -hierarchical -quiet -filter "REF_NAME == $type"]]
      if {$all != $sum} { lappend errors "$type: expected $sum in the Pblocks, found $all in the design" }
    }
  }
  if {[dict exists $checks total]} {
    dict for {type n} [dict get $checks total] {
      set found [llength [get_cells -hierarchical -quiet -filter "REF_NAME == $type"]]
      lappend report "$type $found"
      if {$found != $n} { lappend errors "$type: expected $n, found $found" }
    }
  }
  if {[dict exists $checks frame_ram]} {
    set err [fp_frame_ram [dict get $checks frame_ram]]
    lappend report [lindex $err 0]
    if {[lindex $err 1] ne ""} { lappend errors [lindex $err 1] }
  }
  if {[dict get $::fp leftover] ne "null"} {
    set loose [llength [get_cells -hierarchical -quiet -filter {IS_PRIMITIVE && PBLOCK == ""}]]
    lappend report "primitives outside the Pblocks $loose"
  }
  puts "==== checks $tag: [join $report {, }] ===="
  if {[llength $errors] > 0} {
    error "checks $tag failed:\n  [join $errors "\n  "]"
  }
}

# ---- Place and route stage -------------------------------------------------
# After placement Vivado may replicate unlocked registers (*_replica*), so the
# placed checks count only the crossing registers (sll and crossing sets, which
# keep DONT_TOUCH) and the link registers (without replicas), and the DSPs.
# A build may clear DONT_TOUCH on a distribution stage (CASCADE_UNLOCK_EXTRA: the
# u_pipe stage-2 registers, ctrl_slr_dist). The RX-to-distribution chain
# checks then fail if phys_opt_design replicates one of them.

# The device SLR of each Pblock of the data.
proc fp_pblock_slr {} {
  set out [dict create]
  foreach p [dict get $::fp pblocks] { dict set out [dict get $p name] [dict get $p slr] }
  return $out
}

# The ids of the sets that the placed checks recount: the SLL and crossing
# registers and the link registers.
proc fp_locked_sets {} {
  set ids [dict get $::fp sll]
  if {[dict get $::fp crossing] ne "null"} { lappend ids {*}[dict get $::fp crossing sets] }
  foreach s [dict get $::fp sets] {
    if {[string match {link *} [dict get $s id]]} { lappend ids [dict get $s id] }
  }
  return [lsort -unique $ids]
}

# Reload the data of a placed checkpoint (the route stage of another session).
proc fp_reload {} {
  # Cell queries become Tcl lists; the default limit of 500 truncates them (Common 17-736).
  set_param tcl.collectionResultDisplayLimit 0
  set ::fp [fp_load [fp_default_file]]
}

# No clock buffer: every chip signs off with an ideal clock.
proc fp_check_clock {tag} {
  set bufg [get_cells -hierarchical -quiet -filter {REF_NAME =~ BUFG*}]
  set root [get_property -quiet CLOCK_ROOT [get_nets -quiet -of_objects [get_ports clk]]]
  puts "==== checks $tag: BUFG* cells [llength $bufg], clk CLOCK_ROOT '$root' ===="
  if {[llength $bufg] != 0 || $root ne ""} {
    error "checks $tag: clk has a clock buffer ([llength $bufg] BUFG* cells, CLOCK_ROOT '$root')"
  }
}

# The placed checks: counts and SLRs of the locked sets, USER_CROSSING_SLR and
# fanout one on each crossing net, the DSP counts per Pblock or in total, and
# (with crossing sets) that the worst inter-SLR paths end at an RX register.
proc fp_check_placed {tag} {
  set errors {}
  set pslr [fp_pblock_slr]
  set by_id [dict create]
  foreach s [dict get $::fp sets] { dict set by_id [dict get $s id] $s }
  set rx {}
  foreach id [fp_locked_sets] {
    set s [dict get $by_id $id]
    set cells [fp_no_replicas [fp_cells $id [dict get $s q]]]
    set n [dict get $s count]
    if {$n ne "null" && [llength $cells] != $n} { lappend errors "$id: expected $n cells, found [llength $cells]" }
    set pb [dict get $s pblock]
    if {$pb eq "null" || ![dict exists $pslr $pb]} continue
    set want SLR[dict get $pslr $pb]
    set bad 0
    foreach c $cells {
      set site [get_property LOC [get_cells -quiet $c]]
      if {$site eq "" || [get_property NAME [get_slrs -quiet -of_objects [get_sites -quiet $site]]] ne $want} { incr bad }
    }
    if {$bad} { lappend errors "$id: $bad of [llength $cells] cells unplaced or outside $want" }
  }
  if {[dict get $::fp crossing] ne "null"} {
    set tx_ids [dict get $::fp crossing sets]
    foreach id [dict get $::fp sll] {
      if {$id ni $tx_ids} { lappend rx {*}[fp_cells $id [dict get $by_id $id q]] }
    }
    set nets {}
    foreach id $tx_ids {
      foreach c [fp_cells $id [dict get $by_id $id q]] {
        set net [get_nets -quiet -of_objects [get_pins -quiet -of_objects [get_cells -quiet $c] -filter {DIRECTION == OUT}]]
        set loads [get_pins -quiet -leaf -of_objects $net -filter {DIRECTION == IN}]
        if {[llength $net] != 1 || [llength $loads] != 1} { lappend errors "crossing register $c: [llength $net] nets, [llength $loads] loads" }
        lappend nets {*}$net
      }
    }
    set nets [lsort -unique $nets]
    set lost [expr {[llength $nets] ? [llength [filter -quiet [get_nets -quiet $nets] {USER_CROSSING_SLR != TRUE}]] : 0}]
    if {[llength $nets] != [dict get $::fp crossing nets] || $lost} {
      lappend errors "crossing nets: expected [dict get $::fp crossing nets], found [llength $nets], $lost without USER_CROSSING_SLR"
    }
    set rxnames [dict create]
    foreach c $rx { dict set rxnames $c 1 }
    set paths [get_timing_paths -quiet -inter_slr data_crossing -max_paths 512 -nworst 1]
    set wrong 0
    foreach p $paths {
      set end [get_cells -quiet -of_objects [get_pins -quiet [get_property ENDPOINT_PIN $p]]]
      if {![dict exists $rxnames [get_property -quiet NAME $end]]} { incr wrong }
    }
    puts "==== checks $tag: [llength $paths] worst inter-SLR paths, $wrong ending outside an RX register ===="
    if {$wrong} { lappend errors "$wrong of the worst inter-SLR paths end outside an RX register" }
  }
  set checks [dict get $::fp checks]
  if {[dict exists $checks dsp]} {
    dict for {type per} [dict get $checks dsp] {
      dict for {pb n} $per {
        set found [fp_dsp_in $type $pb]
        if {$found != $n} { lappend errors "$type in $pb: expected $n, found $found" }
      }
    }
  }
  if {[dict exists $checks total]} {
    dict for {type n} [dict get $checks total] {
      set found [llength [get_cells -hierarchical -quiet -filter "REF_NAME == $type"]]
      if {$found != $n} { lappend errors "$type: expected $n, found $found" }
    }
  }
  fp_check_clock $tag
  puts "==== checks $tag: [llength [fp_locked_sets]] register sets checked ===="
  if {[llength $errors] > 0} { error "checks $tag failed:\n  [join $errors "\n  "]" }
}

# The routed checks: the placed checks, ROUTED_FULLY, and no Route 35-4582
# message (a net the router left unrouted or overlapping).
proc fp_check_routed {tag} {
  fp_check_placed $tag
  set full [report_route_status -boolean_check ROUTED_FULLY]
  set n4582 [get_msg_config -count -id {Route 35-4582}]
  puts "==== checks $tag: ROUTED_FULLY $full, Route 35-4582 messages $n4582 ===="
  if {!$full || $n4582 != 0} { error "checks $tag: ROUTED_FULLY $full, Route 35-4582 messages $n4582" }
}

# ---- Structural checks of the design (synthesis and every stage) ----------

# The leaf input pins that the output nets of `cell` drive.
proc fp_loads {cell} {
  set nets [get_nets -quiet -of_objects [get_pins -quiet -of_objects [get_cells -quiet $cell] -filter {DIRECTION == OUT}]]
  if {[llength $nets] == 0} { return {} }
  return [get_pins -quiet -leaf -of_objects $nets -filter {DIRECTION == IN}]
}
proc fp_max_fanout {cells} {
  set m 0
  foreach c $cells { set m [expr {max($m, [llength [fp_loads $c]])}] }
  return $m
}
# The nets of `nets` (names or objects) that a VCC or GND cell does not drive.
proc fp_dynamic_nets {nets} {
  set out {}
  if {[llength $nets] == 0} { return {} }
  foreach net [get_nets -quiet [lsort -unique $nets]] {
    set const 0
    foreach d [get_cells -quiet -of_objects [get_pins -quiet -leaf -of_objects $net -filter {DIRECTION == OUT}]] {
      if {[get_property REF_NAME $d] in {VCC GND}} { set const 1; break }
    }
    if {!$const} { lappend out $net }
  }
  return $out
}
proc fp_cmp {a op b} { return [expr "$a $op $b"] }
# The cells of `cells` that are not phys_opt_design replicas (a plain list: filter needs objects).
proc fp_no_replicas {cells} {
  set out {}
  foreach c $cells { if {![string match *_replica* $c]} { lappend out $c } }
  return $out
}

# One check entry of the data (fpga/gen/floorplan.py, checks.synth and checks.always);
# returns an error text or "".
proc fp_check_entry {e} {
  set label [dict get $e label]
  switch -- [dict get $e kind] {
    count {
      set n 0
      foreach c [fp_cells $label [dict get $e q]] {
        if {[dict exists $e re] && ![regexp [dict get $e re] $c]} continue
        if {[dict exists $e not_re] && [regexp [dict get $e not_re] $c]} continue
        incr n
      }
      if {![fp_cmp $n [dict get $e op] [dict get $e n]]} { return "$label: $n, expected [dict get $e op] [dict get $e n]" }
    }
    fanout {
      set m [fp_max_fanout [fp_cells $label [dict get $e q]]]
      if {![fp_cmp $m [dict get $e op] [dict get $e n]]} { return "$label: maximum fanout $m, expected [dict get $e op] [dict get $e n]" }
    }
    dsp {
      set cells [fp_cells $label [dict get $e q]]
      set mode 0
      set piped 0
      foreach c $cells {
        set o [get_cells -quiet $c]
        if {[get_property DSP_MODE $o] eq [dict get $e mode]} { incr mode }
        if {[get_property AREG $o] == 1 && [get_property BREG $o] == 1 && [get_property MREG $o] == 1 &&
            [get_property PREG $o] == 1} { incr piped }
      }
      set n [dict get $e n]
      if {[llength $cells] != $n || $mode != $n || ([dict get $e pipelined] && $piped != $n)} {
        return "$label: count/mode/pipelined [llength $cells]/$mode/$piped, expected $n"
      }
    }
    dynamic_reset {
      set regs [fp_cells $label [dict get $e q]]
      if {[llength $regs] == 0} { return "" }
      set pins [get_pins -quiet -of_objects [get_cells -quiet $regs] -filter {DIRECTION == IN && NAME =~ */R}]
      if {[llength $pins] == 0} { return "" }
      set nets [fp_dynamic_nets [get_nets -quiet -of_objects $pins]]
      if {[llength $nets] != 0} { return "$label: [llength $nets] dynamic reset nets" }
    }
    nets {
      if {[dict exists $e pins]} {
        set pins [get_pins -hierarchical -quiet -filter [dict get $e pins]]
        if {[llength $pins] == 0} { return "$label: no pins" }
        set nets [get_nets -quiet -of_objects $pins]
      } else {
        set nets [get_nets -hierarchical -quiet -filter [dict get $e nets]]
      }
      set nets [fp_dynamic_nets $nets]
      set m 0
      foreach net $nets { set m [expr {max($m, [llength [get_pins -quiet -leaf -of_objects [get_nets -quiet $net] -filter {DIRECTION == IN}]])}] }
      if {[llength $nets] < [dict get $e min] || $m > [dict get $e fanout]} {
        return "$label: [llength $nets] nets (at least [dict get $e min]), maximum fanout $m (at most [dict get $e fanout])"
      }
    }
    chain - chain_q {
      if {[dict get $e kind] eq "chain"} {
        set q ""
        foreach x [dict get $::fp sets] { if {[dict get $x id] eq [dict get $e set]} { set q [dict get $x q] } }
        set cells [fp_cells [dict get $e set] $q]
      } else {
        set cells [fp_cells $label [dict get $e q]]
      }
      set cells [fp_no_replicas $cells]
      if {[llength $cells] != [dict get $e n]} { return "$label: [llength $cells] sources, expected [dict get $e n]" }
      foreach c $cells {
        set loads {}
        foreach l [fp_loads $c] {
          set name [get_property NAME [get_cells -quiet -of_objects [get_pins -quiet $l]]]
          if {[dict get $e ignore] eq "" || ![string match [dict get $e ignore] $name]} { lappend loads $name }
        }
        if {[llength $loads] != 1 || ![string match [dict get $e sink] [lindex $loads 0]]} {
          return "$label: $c drives $loads"
        }
      }
    }
    default { return "$label: unknown check kind [dict get $e kind]" }
  }
  return ""
}

# The structural checks of `stage` (synth: the synth and always entries, the
# counts of the floorplan queries, the totals and the frame RAM style; placed:
# the always entries) on the open design, without Pblocks. Needs ::fp
# (fp_reload) and the procs of floorplan.tcl.
proc fp_check_design {tag stage} {
  set checks [dict get $::fp checks]
  set entries [expr {[dict exists $checks always] ? [dict get $checks always] : {}}]
  if {$stage eq "synth" && [dict exists $checks synth]} { lappend entries {*}[dict get $checks synth] }
  set errors {}
  foreach e $entries {
    set err [fp_check_entry $e]
    if {$err ne ""} { lappend errors $err }
  }
  if {$stage eq "synth"} {
    foreach s [dict get $::fp sets] {
      set q [dict get $s q]
      if {[dict get $q kind] eq "children"} continue
      set n [dict get $s count]
      if {$n eq "null" && ![dict exists $s nonempty]} continue
      set found [llength [fp_cells [dict get $s id] $q]]
      if {$n ne "null" && $found != $n} { lappend errors "[dict get $s id]: expected $n cells, found $found" }
      if {[dict exists $s nonempty] && $found == 0} { lappend errors "[dict get $s id]: no cells" }
    }
    if {[dict exists $checks total]} {
      dict for {type n} [dict get $checks total] {
        set found [llength [get_cells -hierarchical -quiet -filter "REF_NAME == $type"]]
        if {$found != $n} { lappend errors "$type: expected $n, found $found" }
      }
    }
    if {[dict exists $checks frame_ram]} {
      set err [lindex [fp_frame_ram [dict get $checks frame_ram]] 1]
      if {$err ne ""} { lappend errors $err }
    }
  }
  puts "==== checks $tag: [llength $entries] structural checks, [llength $errors] failed ===="
  if {[llength $errors] > 0} { error "checks $tag failed:\n  [join $errors "\n  "]" }
}

# BB: the placed cells of each top-level block and of each stream-pipe stage per SLR, into `out`.
proc fp_slr_report {out} {
  set checks [dict get $::fp checks]
  if {![dict exists $checks slr_report]} return
  set pipe_re [dict get $checks slr_report]
  set counts [dict create]
  foreach slr [get_slrs] {
    foreach name [get_cells -quiet -of_objects [get_sites -quiet -of_objects $slr -filter IS_USED]] {
      if {[regexp $pipe_re $name -> pipe stage]} { set key "$pipe d$stage" } else { set key [lindex [split $name /] 0] }
      dict incr counts "$key|$slr"
    }
  }
  set f [open $out w]
  foreach key [lsort -dictionary -unique [lmap k [dict keys $counts] {lindex [split $k |] 0}]] {
    set line "$key:"
    foreach slr [get_slrs] { if {[dict exists $counts "$key|$slr"]} { append line " $slr=[dict get $counts "$key|$slr"]" } }
    puts $f $line
  }
  close $f
}
