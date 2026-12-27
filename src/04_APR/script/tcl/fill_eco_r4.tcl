# Timing ECO after the metal fill was read back (read_fill.tcl), starting from fill2.
# Names are specific to this run.
set A u_TOP_u_TPU_u_ACC
set W u_TOP_u_TPU_u_WMEM_Wrapper
set U u_TOP_u_TPU_u_UB_Wrapper
set LIB N16ADFP_StdCell
set eco {}

# On every path below the slack limit, swap the slowest SVT combinational cell to LVT.
# Same footprint, so no placement or routing change.
proc swap_slowest {slack} {
    set cells {}
    foreach_in_collection path [get_timing_paths -max_paths 9000 -slack_lesser_than $slack] {
        set worst {}
        set worst_delay 0
        set last 0
        foreach_in_collection point [get_attribute $path points] {
            set arrival [get_attribute $point arrival]
            set pin [get_attribute $point object]
            if {[get_attribute $pin object_class] == "pin" && [get_attribute $pin direction] == "out"} {
                set cell [get_cells -of_objects $pin]
                set ref [get_attribute $cell ref_name]
                if {![get_attribute $cell is_sequential] && [string match *P90 $ref] && $arrival-$last > $worst_delay} {
                    set worst $cell
                    set worst_delay [expr {$arrival-$last}]
                }
            }
            set last $arrival
        }
        if {$worst != ""} {append_to_collection -unique cells $worst}
    }
    foreach_in_collection cell $cells {
        size_cell $cell $::LIB/[get_attribute $cell ref_name]LVT
    }
}
proc add_repeaters {pin points} {
    global eco LIB
    foreach {x y} $points {
        set cell [add_buffer -lib_cell $LIB/BUFFD8BWP16P90LVT [get_pins $pin]]
        set_cell_location -coordinates "$x $y" $cell
        append_to_collection eco $cell
    }
}
proc resize {cell ref} {
    global eco LIB
    size_cell [get_cells $cell] $LIB/$ref
    append_to_collection eco [get_cells $cell]
}
# add a hold buffer where the endpoint has setup slack to spare
proc fix_hold {limit setup_limit} {
    global eco LIB
    foreach_in_collection path [get_timing_paths -delay_type min -max_paths 900 -slack_lesser_than $limit] {
        set pin [get_attribute $path endpoint]
        if {[get_attribute [get_timing_paths -to $pin] slack] > $setup_limit} {
            append_to_collection eco [add_buffer -lib_cell $LIB/BUFFD2BWP20P90 $pin]
        }
    }
}
# same, but an LVT buffer (faster) where setup slack is between 30 and 60 ps
proc fix_hold_tight {limit} {
    global eco LIB
    foreach_in_collection path [get_timing_paths -delay_type min -max_paths 300 -slack_lesser_than $limit] {
        set pin [get_attribute $path endpoint]
        set setup_slack [get_attribute [get_timing_paths -to $pin] slack]
        if {$setup_slack > 0.06} {
            append_to_collection eco [add_buffer -lib_cell $LIB/BUFFD2BWP20P90 $pin]
        } elseif {$setup_slack > 0.03} {
            append_to_collection eco [add_buffer -lib_cell $LIB/BUFFD2BWP20P90LVT $pin]
        }
    }
}
proc legalize_and_route {} {
    global eco
    # with fillers present, remove only the ones in the way
    place_eco_cells -cells $eco -legalize_only -legalize_mode minimum_physical_impact \
        -remove_filler_references [get_lib_cells N16ADFP_StdCell/FILL*BWP16P90*]
    connect_pg_net
    set_pad_voltage
    redirect route_eco.log {route_eco -reuse_existing_global_route true}
    redirect check_routes.log {check_routes}
    update_timing -full
}

# with the fill in: 384 -> 13 setup violations
swap_slowest 0.002
swap_slowest 0.003
swap_slowest 0.003

# clock trunk inverters: the clock arrives about 22 ps earlier, which closes all output paths
set clock_inv [get_cells {ZCTSINV_2686507_94899 ZCTSINV_2686298_94891}]
set_attribute $clock_inv physical_status placed
size_cell ZCTSINV_2686507_94899 $LIB/CKND12BWP16P90LVT
size_cell ZCTSINV_2686298_94891 $LIB/CKND8BWP16P90LVT
save_step fill3

# round 1: inputs and long wires
add_repeaters ipad_host_data_i_1/C {427 1584 301 1584}
add_repeaters ipad_host_data_i_7/C {868 1470 931 1584}
add_repeaters ipad_host_data_i_6/C {868 1584}
add_repeaters HFSINV_450_7716/ZN {770 965}
add_repeaters HFSBUF_360_7714/Z {905 635}
add_repeaters copt_gre_mt_inst_115994/Z {1340 240 1145 240}
add_repeaters $A/ctmTdsLR_8_70346/ZN {735 620}
add_repeaters $W/U507/ZN {1515 1080}
# reset had two delay buffers that the hold slack does not need
remove_buffers [get_cells {ropt_d_inst_122198 ropt_d_inst_122197}]
resize copt_gre_mt_inst_115994 BUFFD8BWP20P90LVT
resize HFSBUF_3083_36938 BUFFD4BWP20P90LVT
resize HFSINV_491_21766 INVD4BWP20P90LVT
fix_hold 0.001 0.04

# the fill is stale once routing changes, and the fillers have to make room
remove_fill_cells [get_fill_cells]
remove_cells [get_cells -filter ref_name=~FILL*BWP16P90*]
append_to_collection eco $clock_inv
legalize_and_route
set_attribute $clock_inv physical_status application_fixed

# round 2
set eco {}
resize gre_INV_1676_inst_118021 INVD8BWP16P90LVT
resize gre_INV_1336_inst_118020 CKND12BWP16P90LVT
resize gre_BUF_621_inst_118018 BUFFD8BWP16P90LVT
resize $W/ropt_d_inst_122217 BUFFD2BWP20P90LVT
resize U54617 INVD4BWP16P90LVT
resize u_TOP_u_TPU_u_RSA/U148499 AO22D1BWP20P90
add_repeaters u_IO_REG_rst_sync_reg_1_/CDN {600 830}
add_repeaters $W/BANK_GEN_5__WIDTH_GEN_0__u_Weight_Memory/Q[35] {1529 1290}
add_repeaters $U/HFSINV_325_10621/ZN {612 605}
fix_hold 0.003 0.06
legalize_and_route
save_step fx1

# round 3: double-width M7+ wire on the two long reset nets, and one M6 Forbidden Pitch
set reset_nets [get_nets -of_objects [get_pins {ipad_rst_n/C gre_INV_1336_inst_118020/ZN}]]
set_routing_rule -rule W2 -min_routing_layer M7 -min_layer_mode allow_pin_connection $reset_nets
remove_routes -nets $reset_nets -detail_route
create_routing_blockage -layers M6 -zero_spacing -name_prefix fpb -boundary {{523.692 430.675} {524.644 430.913}}
legalize_and_route
remove_routing_blockages [get_routing_blockages fpb*]
save_step fx2

# With a new fill read back fx2 has 3 setup violations (-4.0 ps) and no hold violation.
swap_slowest 0.004
swap_slowest 0.003
for {set i 0} {$i < 4} {incr i} {swap_slowest 0.002}
for {set i 0} {$i < 3} {incr i} {swap_slowest 0.003}

# round 4: the swaps made two carry-save endpoints fail hold
set eco {}
resize u_TOP_u_TPU_u_RSA/U148499 AO22D1BWP20P90
resize u_TOP_u_TPU_u_RSA/eco_cell_5_0 DEL025D1BWP20P90
fix_hold_tight 0.0015
remove_fill_cells [get_fill_cells]
legalize_and_route
save_step fx3

# fillers (create_fillers.tcl), then a new GDS and fill: setup +0.9 ps, hold +1.0 ps.
# The full ICV DRC leaves CB2_FC.S.1 only and the antenna check is clean.
source $P/create_fillers.tcl
save_step fil2
source $P/read_fill.tcl
save_step fill4

# round 5: the fill also pushed 87 max_transition (worst 0.51 against 0.44 ns at SRAM inputs) and
# 29 max_capacitance over the limit. All are weak cells on long wires, so put a buffer beside the driver.
# Left alone: two clock inverters (under 1 ps over the CTS target) and four tie cells with 129-449 loads.
set eco {}
redirect -variable report {report_constraints -all_violators -max_transition -max_capacitance}
set drivers {}
foreach line [split $report \n] {
    if {![regexp {^   (\S+)} $line match name]} {continue}
    set net [get_nets -quiet $name]
    if {[sizeof_collection $net] == 0} {continue}
    set driver [get_pins -leaf -of_objects $net -filter "direction==out"]
    if {[regexp {ZCTS|U3733/|U3732/|/U46/|/U45/} [get_object_name $driver]]} {continue}
    append_to_collection -unique drivers $driver
}
remove_fill_cells [get_fill_cells]
foreach_in_collection driver $drivers {
    append_to_collection eco [add_buffer -lib_cell $LIB/BUFFD8BWP16P90LVT $driver]
}
legalize_and_route
save_step fx4

# round 6: checked against the previous fill, which is close enough for a small ECO
source $P/read_fill.tcl
for {set i 0} {$i < 4} {incr i} {swap_slowest 0.003}
set eco {}
resize u_TOP_u_TPU_u_RSA/U148499 AO22D1BWP20P90
append_to_collection eco [add_buffer -lib_cell $LIB/BUFFD8BWP16P90LVT [get_pins $W/U312/ZN]]
fix_hold_tight 0.002
remove_fill_cells [get_fill_cells]
legalize_and_route
save_step fx5

# fillers and a new fill again. fill5 is the final block: setup +0.7 ps, hold +1.0 ps.
source $P/create_fillers.tcl
save_step fil5
source $P/read_fill.tcl
save_step fill5
