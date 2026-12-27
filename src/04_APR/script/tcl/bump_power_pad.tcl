# The 20 bumps placed for the power pads come on _default_rdl_* nets with no pad pin.
# Move them to the supplies, in the same checkerboard as pg_bump.tcl.
# 4_0 and 6_10 have no M11 under them and stay open.
# remove_corner_vias comes from pg_bump.tcl; after a restart of ICC2, copy that proc in first.
proc move_bump {net list} {
    set pins {}
    foreach b $list {
        set p [get_pins -physical_context default_bump_array_0_$b/BUMP]
        disconnect_net -net [get_nets -of_objects $p] $p
        connect_pg_net -net $net $p
        append_to_collection pins $p
    }
    return $pins
}
set vdd_pad_bump [move_bump VDD {0_2 0_4 0_6 1_3 1_5 1_7 9_1 9_3 9_5 9_7}]
set vss_pad_bump [move_bump VSS {10_3 10_5 10_7 1_8}]
# the bump in front of io_power1, 2, 3 and 4
move_bump VDDPST {3_0 10_1 7_10 0_8}
# IO pad supply is 1.8 V +/-10%; connect_pg_net clears it
set_voltage 1.62 -corners max -object_list VDDPST
set_voltage 1.98 -corners min -object_list VDDPST

# AP wires from the VDDPST landing area of the pad to the bump.
# The wire has to cover the whole M11 landing, or the via is rejected.
# Nothing should be printed here: a line means there is already AP metal of another net.
proc ap_wire {net x0 y0 x1 y1} {
    foreach_in_collection s [get_shapes -quiet -filter layer_name==AP -intersect [list [list $x0 $y0] [list $x1 $y1]]] {
        set other [get_attribute -quiet $s net.name]
        if {$other ne $net} {puts "WARN AP wire at $x0 $y0 meets net $other"}
    }
    create_shape -shape_type rect -layer AP -net $net -shape_use stripe -boundary "{$x0 $y0} {$x1 $y1}"
}
ap_wire VDDPST 10 619.512 162 641.512
ap_wire VDDPST 1661 1181.512 1809 1203.512
ap_wire VDDPST 1331.512 10 1353.512 162
# io_power2 sits between two bumps: go down, then sideways.
# The block fills the notch between the wire and the slope of the bump (AP.S.1, G.2).
# 30 um high: 42 um breaks the AP maximum width.
ap_wire VDDPST 244.512 1661.616 266.512 1809
ap_wire VDDPST 244.512 1661.616 311.616 1691.616

create_pg_vias -nets VSS -pins $vss_pad_bump -from_layers M11 -to_layers AP -tag rvp
create_pg_vias -nets VDD -pins $vdd_pad_bump -from_layers M11 -to_layers AP -tag rvp
create_pg_vias -nets VDDPST -pins [get_pins -all io_power*/VDDPST] -from_layers M11 -to_layers AP -tag rvp
remove_corner_vias $vss_pad_bump
remove_corner_vias $vdd_pad_bump
