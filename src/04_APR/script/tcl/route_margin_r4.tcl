# Fillers shift the parasitics by a few tenths of a ps, enough to break paths that just met timing.
# Swap one cell per near-critical path to the same-footprint LVT version, so placement stays the same.
# Names at the bottom are specific to this run.
set LIB_STD N16ADFP_StdCell

# slowest SVT combinational cell on a path
proc slowest_svt_cell {path} {
    set worst_delay 0
    set worst_cell {}
    set last_arrival 0
    foreach_in_collection point [get_attribute $path points] {
        set obj [get_attribute $point object]
        set arrival [get_attribute $point arrival]
        set cell [get_cells -quiet -of_objects $obj]
        if {[get_attribute $obj direction] eq "out" && [sizeof_collection $cell] > 0
            && $arrival - $last_arrival > $worst_delay
            && [string match *P90 [get_attribute $cell ref_name]]
            && ![get_attribute $cell is_sequential]} {
            set worst_delay [expr {$arrival - $last_arrival}]
            set worst_cell [get_object_name $cell]
        }
        set last_arrival $arrival
    }
    return $worst_cell
}

proc swap_to_lvt {slack_limit} {
    global LIB_STD
    set swap {}
    foreach_in_collection path [get_timing_paths -max_paths 500 -slack_lesser_than $slack_limit] {
        lappend swap [slowest_svt_cell $path]
    }
    foreach cell [lsort -unique $swap] {
        if {$cell eq ""} {continue}
        catch {size_cell $cell $LIB_STD/[get_attribute [get_cells $cell] ref_name]LVT}
    }
}

# first pass: 151 cells, picked from the paths under 2 ps measured with fillers in
swap_to_lvt 0.002

# a full adder also drives a short SUM path, so its LVT version broke hold by 3 ps
size_cell U2087 $LIB_STD/FA1D2BWP16P90
size_cell ctmTdsLR_1_109671 $LIB_STD/OAI21D2BWP20P90LVT

# second pass: 7 cells
swap_to_lvt 0.002

# hold under 0.7 ps with plenty of setup slack: 11 buffers
set hold_eco {}
foreach_in_collection path [get_timing_paths -delay_type min -max_paths 99 -slack_lesser_than 0.0007] {
    set endpoint [get_attribute $path endpoint]
    if {[get_attribute [get_timing_paths -to $endpoint] slack] < 0.08} {continue}
    append_to_collection hold_eco [add_buffer -lib_cell $LIB_STD/BUFFD2BWP20P90 $endpoint]
}
place_eco_cells -cells $hold_eco -legalize_only -legalize_mode minimum_physical_impact

# host_data_o[5] and [7]: double-width wire (rule W2 comes from route_eco_r4.tcl)
set wide_nets [get_nets -of_objects [get_pins "opad_host_data_o_5/I opad_host_data_o_7/I"]]
set_routing_rule -rule W2 -min_routing_layer M7 -min_layer_mode allow_pin_connection $wide_nets
remove_routes -nets $wide_nets -detail_route
connect_pg_net
set_pad_voltage
route_eco -reuse_existing_global_route true

# The layer limit also keeps the router from fixing same-net spacing at the driver pin.
# Drop it once the long wire is on M10 and repair only what is left.
set driver_net [get_nets -of_objects [get_pins opad_host_data_o_5/I]]
set_routing_rule -clear $driver_net
set_routing_rule -rule W2 $driver_net
route_detail -incremental true -initial_drc_from_input true
