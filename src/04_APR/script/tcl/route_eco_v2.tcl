# Record of the manual ECO after 05_route.tcl (library CHIP, 2026-12-27). Cell names and coordinates
# belong to this run, so read it as an example. The procs come from tcl/eco.tcl.
# ropt8: setup busy -1.6 ps and host_data_o[6] -1.3 ps, hold clean, one M6 Forbidden Pitch.
source ./script/tcl/eco.tcl
block_m6_pitch                          ;# proc from 05_route.tcl

# drivers of the nets with an input transition above v ns
proc slow_drivers {v} {
    set d {}
    append_to_collection -unique d [get_pins -quiet -leaf -of_objects \
        [get_nets -of_objects [get_pins -hier -filter "direction==in&&actual_rise_transition_max>$v"]] \
        -filter direction==out]
    return $d
}
set slow [slow_drivers .39]

# round 1: margin for the metal fill (last time the fill cost up to 76 ps and 87 slow nets)
swap_slowest 0.01                       ;# 1470 cells

# clock trunk right behind the clock pad: the whole clock comes earlier, which only helps the outputs
set ck [get_cells {ccd_setup_inst_118926 ZCTSINV_2678173_94457}]
set_attribute $ck physical_status placed
resize ccd_setup_inst_118926 BUFFD4BWP20P90LVT
resize ZCTSINV_2678173_94457 CKND8BWP16P90LVT

# the inputs lose the same amount, so speed up the long wires from the input pads
add_repeaters ipad_host_data_i_7/C {930 1584 1055 1650}
add_repeaters ipad_host_data_i_6/C {940 1600}
add_repeaters ipad_host_type_0/C {150 910}
add_repeaters ipad_rst_n/C {234 780 234 600}
resize gre_BUF_96_inst_116706 BUFFD4BWP16P90LVT

# one buffer beside each slow driver
foreach_in_collection d $slow {
    append_to_collection eco [add_buffer -lib_cell $LIB_STD/BUFFD8BWP16P90LVT $d]
}
legalize_and_route
# -> setup -21 ps / 20 (host_type[0] took a slow detour), hold -47 ps / 82 (faster SRAM inputs)

# round 2
set eco {}
add_repeaters eco_cell_2_0/Z {234 1000}
resize ropt_d_inst_118529 BUFFD4BWP16P90LVT
swap_slowest 0.01                       ;# 225 cells
fix_hold 0.002                          ;# 283 buffers
legalize_and_route
# -> setup clean (+2.3 ps), hold -9.4 ps / 16, DRC 0, antenna 0

# round 3: at four XOR endpoints the short path only joins the critical one at the last gate.
# The endpoint has no setup slack to spare, but the pin where the short path enters has 750 ps.
set eco {}
swap_slowest 0.007                      ;# 36 cells
fix_hold 0.003
fix_hold 0.001
foreach p {u_TOP_u_TPU_u_RSA/U148192/A1 ctmTdsLR_1_73840/A1 U49040/A2 U48012/A2} {
    append_to_collection eco [add_buffer -lib_cell $LIB_STD/BUFFD2BWP20P90 [get_pins $p]]
}
legalize_and_route
# -> setup +2.9 ps, hold -0.7 ps / 1, one M6 Forbidden Pitch, two antenna errors on 245 and 380 um nets

# round 4
set eco {}
set W u_TOP_u_TPU_u_WMEM_Wrapper
block_m6_pitch
add_repeaters $W/eco_cell_871_0/I {1330 765}
add_repeaters $W/BANK_GEN_15__WIDTH_GEN_0__u_Weight_Memory/Q[10] {1300 745 1215 800}
foreach p {U68332/A1 U67595/A2} {
    append_to_collection eco [add_buffer -lib_cell $LIB_STD/BUFFD2BWP20P90 [get_pins $p]]
}
legalize_and_route
# -> setup and hold clean (hold +2.0 ps), a short and an antenna error left on group_data_i[10]

# round 5: a buffer beside the driver takes the long branch off the net
set eco {}
block_m6_pitch
add_repeaters $W/eco_cell_891_0/I {1275 822}
legalize_and_route
# -> only one M6 Forbidden Pitch left, on eco_net_892_0. It slides along the same track, so block the
# whole piece. Without -initial_drc_from_input, or the router does not see the wires under the blockage.
create_routing_blockage -layers M6 -zero_spacing -name_prefix fpb -boundary {{1340 704.995} {1386 705.233}}
route_detail -incremental true
check_routes                            ;# DRC 0, antenna 0
# next: 05_route_final.tcl
