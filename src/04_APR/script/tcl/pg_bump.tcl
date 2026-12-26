# connect the unused bumps to the core supply: M10 - M11 - RV - AP bump
create_pg_mesh_pattern mesh_pattern_11 -layers {{{vertical_layer : M11} {width : 4} {spacing : 4.064} {pitch : 16.128} {trim : false}}}
set_pg_strategy Strategy_11 -core -pattern {{name : mesh_pattern_11}{nets : {VSS VDD}}} -extension {{{nets : {VSS VDD}}{stop : outermost_ring}}}
set_pg_strategy_via_rule via_rule_11 -via_rule {{{{existing : strap}{nets : {VDD VSS}}{layers : {M10}}}{via_master : default}}}
compile_pg -strategies Strategy_11 -via_rule via_rule_11

# 150 free bumps, VDD/VSS in a checkerboard.
# The 9 free bumps in the outer columns have no M11 under them and stay unconnected.
set vdd_bump {}
set vss_bump {}
foreach_in_collection b [get_cells -filter ref_name=~PAD80*] {
    set p [get_pins -physical_context -of_objects $b]
    if {[sizeof_collection [get_nets -quiet -of_objects $p]]} {continue}
    regexp {_(\d+)_(\d+)$} [get_object_name $b] - r c
    if {$c==0 || $c==13} {continue}
    if {($r+$c)%2} {
        append_to_collection vss_bump $p
    } else {
        append_to_collection vdd_bump $p
    }
}
connect_pg_net -net VDD $vdd_bump
connect_pg_net -net VSS $vss_bump
create_pg_vias -nets VDD -pins $vdd_bump -from_layers M11 -to_layers AP -tag rvb
create_pg_vias -nets VSS -pins $vss_bump -from_layers M11 -to_layers AP -tag rvb

# supply points for analyze_power_plan: the centre of every connected bump
proc set_bump_supply {net pins} {
    foreach_in_collection p $pins {
        lassign [join [get_attribute $p bbox]] a b c d
        set_virtual_pad -net $net -layer AP -coordinate [list [expr ($a+$c)/2] [expr ($b+$d)/2]]
    }
}
