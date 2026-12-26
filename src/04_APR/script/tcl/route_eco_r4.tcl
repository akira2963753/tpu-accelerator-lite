# Manual ECO after ropt8 on CHIP_R4. Names are specific to this run.
set W u_TOP_u_TPU_u_WMEM_Wrapper
set F u_IO_REG_pad_data_o_reg_4_
set LIB N16ADFP_StdCell
set eco {}

proc add_buf_at {pin x y ref} {
    global eco LIB
    set c [add_buffer -lib_cell $LIB/$ref [get_pins $pin]]
    set_cell_location -coordinates "$x $y" $c
    append_to_collection eco $c
    return $c
}
proc resize {cell ref} {
    global eco LIB
    size_cell $cell -lib_cell $LIB/$ref
    append_to_collection eco [get_cells $cell]
}

# Antenna: 450-670 um nets into a small gate. The library has no antenna diode and one buffer at the
# sink is not enough, every segment has to stay under about 150 um. Far end first, because each
# add_buffer goes right behind the driver.
foreach {pin points} [list \
    $W/ZBUF_420_inst_89476/Z {1215 966 1070 966 925 966} \
    $W/HFSINV_630_8901/ZN {1310 958 1215 970 1070 985 925 1000} \
    u_TOP_u_TPU_u_WPU_rweight_reg_153_/Q {1175 845 1070 858 965 870} \
] {
    foreach {x y} $points { add_buf_at $pin $x $y BUFFD16BWP16P90LVT }
}

# Setup: crosstalk on a 260 um net, one weak inverter, and the clock inverters of the IO_REG output
add_buf_at $W/U1205/A3 1397 1284 BUFFD8BWP16P90LVT
resize $W/HFSINV_1016_18767 INVD2BWP16P90LVT
resize ZCTSINV_404990_94881 CKND16BWP16P90LVT
resize ZCTSINV_404822_94848 CKND16BWP16P90LVT

# host_data_o[4]: an inverter pair is faster than two buffers, and double-width M8+ wire halves the R
remove_buffers [get_cells "ZBUF_130_inst_95163 ZBUF_4_inst_95162"]
set pair [add_buffer -inverter_pair -lib_cell $LIB/INVD16BWP16P90LVT [get_pins $F/Q]]
append_to_collection eco $pair
set inv_near [get_cells -of_objects [get_pins -of_objects [get_nets -of_objects [get_pins $F/Q]] -filter "direction==in"]]
set inv_far [remove_from_collection $pair $inv_near]
set_cell_location -coordinates {1400.4 832} $inv_near
set_cell_location -coordinates {1579.2 833} $inv_far
create_routing_rule W2 -widths {M8 0.124 M9 0.124} -spacings {M8 0.128 M9 0.128}
set out_nets [get_nets -of_objects [get_pins -of_objects $pair -filter "name==ZN"]]
set_routing_rule -rule W2 -min_routing_layer M8 -min_layer_mode allow_pin_connection $out_nets
remove_routes -nets $out_nets -detail_route

# Hold: all below 0.5 ps, on SRAM input pins with more than 380 ps of setup slack
set hold_pins {}
foreach_in_collection p [get_timing_paths -delay_type min -max_paths 20 -slack_lesser_than 0] {
    append_to_collection hold_pins [get_attribute $p endpoint]
}
foreach_in_collection p $hold_pins {
    append_to_collection eco [add_buffer -lib_cell $LIB/BUFFD2BWP20P90 $p]
}

place_eco_cells -cells $eco -legalize_only -legalize_mode minimum_physical_impact
connect_pg_net
set_pad_voltage
route_eco -reuse_existing_global_route true

# new wires can land on the forbidden M6 track again
redirect er_eco.log check_routes
if {[block_m6_pitch] > 0} { route_eco -reuse_existing_global_route true }
