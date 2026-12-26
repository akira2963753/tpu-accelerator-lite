# The bumps placed for the power pads come on _default_rdl_* nets with no pad pin.
# Move them to the supplies. 0_0, 4_0 and 9_13 have no M11 above them and stay open.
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
set vss_pad_bump [move_bump VSS {12_5 13_4 12_7 13_6 13_8 0_9 0_5 0_1 12_3 0_11}]
set vdd_pad_bump [move_bump VDD {13_9 0_8 0_4}]
# the bump right in front of each io_power pad
move_bump VDDPST {3_0 13_2 10_13 0_12}
set_pad_voltage

# AP wires from the VDDPST landing area of the pad to the bump.
# The wire has to cover the whole M11 landing, or the via is rejected.
proc ap_wire {net x0 y0 x1 y1} {
    create_shape -shape_type rect -layer AP -net $net -shape_use stripe -boundary "{$x0 $y0} {$x1 $y1}"
}
ap_wire VDDPST 10 489 122 511
ap_wire VDDPST 309 1670 331 1809
ap_wire VDDPST 309 1670 361 1692
ap_wire VDDPST 1680 1291 1809 1313
ap_wire VDDPST 1531 10 1553 122

create_pg_vias -nets VSS -pins $vss_pad_bump -from_layers M11 -to_layers AP -tag rvp
create_pg_vias -nets VDD -pins $vdd_pad_bump -from_layers M11 -to_layers AP -tag rvp
create_pg_vias -nets VDDPST -pins [get_pins -all io_power*/VDDPST] -from_layers M11 -to_layers AP -tag rvp
