# connect the unused bumps to the core supply: M10 - M11 - RV - AP bump
create_pg_mesh_pattern mesh_pattern_11 -layers {{{vertical_layer : M11} {width : 4} {spacing : 4.064} {pitch : 16.128} {trim : false}}}
set_pg_strategy Strategy_11 -core -pattern {{name : mesh_pattern_11}{nets : {VSS VDD}}} -extension {{{nets : {VSS VDD}}{stop : outermost_ring}}}
set_pg_strategy_via_rule via_rule_11 -via_rule {{{{existing : strap}{nets : {VDD VSS}}{layers : {M10}}}{via_master : default}}}
compile_pg -strategies Strategy_11 -via_rule via_rule_11

# 11 x 11 bumps, 75 of them free. VDD/VSS in a checkerboard: 35 VDD, 36 VSS.
# 0_0, 0_10, 1_10 and 10_10 are in the outer columns, have no M11 under them and stay open.
set vdd_bump {}
set vss_bump {}
foreach_in_collection b [get_cells -filter ref_name=~PAD80*] {
    set p [get_pins -physical_context -of_objects $b]
    if {[sizeof_collection [get_nets -quiet -of_objects $p]]} {continue}
    regexp {_(\d+)_(\d+)$} [get_object_name $b] - r c
    if {$c==0 || $c==10} {continue}
    if {($r+$c)%2} {
        append_to_collection vss_bump $p
    } else {
        append_to_collection vdd_bump $p
    }
}
puts "free bumps: VDD [sizeof_collection $vdd_bump], VSS [sizeof_collection $vss_bump]"
connect_pg_net -net VDD $vdd_bump
connect_pg_net -net VSS $vss_bump
create_pg_vias -nets VDD -pins $vdd_bump -from_layers M11 -to_layers AP -tag rvb
create_pg_vias -nets VSS -pins $vss_bump -from_layers M11 -to_layers AP -tag rvb

# The bump is an octagon, 84 um wide. Vias in its cut-off corners touch nothing and break AP.S.1.
proc remove_corner_vias {pins} {
    set stray {}
    foreach_in_collection p $pins {
        lassign [join [get_attribute $p bbox]] a b c d
        set x [expr {($a+$c)/2}]
        set y [expr {($b+$d)/2}]
        foreach_in_collection v [get_vias -quiet -filter via_def_name==VIA11AP -intersect [list [list $a $b] [list $c $d]]] {
            lassign [join [get_attribute $v bbox]] a1 b1 c1 d1
            if {abs(($a1+$c1)/2-$x)+abs(($b1+$d1)/2-$y) > 59.4} {append_to_collection stray $v}
        }
    }
    puts "corner vias removed: [sizeof_collection $stray]"
    if {[sizeof_collection $stray]} {remove_vias $stray}
}
remove_corner_vias $vdd_bump
remove_corner_vias $vss_bump

# The last VDD strap (x = 1578.552) is past the end of the M10 VDD straps and has no bump above it.
# It is the only floating wire, so remove it.
remove_shapes [check_pg_connectivity -nets VDD]

# supply points for analyze_power_plan: the centre of every connected bump
proc set_bump_supply {net pins} {
    foreach_in_collection p $pins {
        lassign [join [get_attribute $p bbox]] a b c d
        set_virtual_pad -net $net -layer AP -coordinate [list [expr ($a+$c)/2] [expr ($b+$d)/2]]
    }
}
