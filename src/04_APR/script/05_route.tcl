# setup uncertainty must be 0.10 here (03 uses 0.14, 04 puts it back)
current_scenario Mfunc:max
report_clocks -skew

# The bump nets are routed on AP, so keep the router away from them.
set bump_all [get_nets -of_objects [get_pins -physical_context default_bump_array_*/BUMP]]
set bump_all [remove_from_collection $bump_all [get_nets {VDD VSS}]]
set bump_net [filter_collection $bump_all name!~_default_rdl_*]
puts "signal bump nets: [sizeof_collection $bump_net]"          ;# 26
remove_routes -nets $bump_all -global_route -detail_route
set_attribute $bump_all physical_status locked

# M11 is for the power straps and the bump vias
set_ignored_layers -max_routing_layer M10
check_routability

source ./script/tcl/route_app_options.tcl
set_app_options -name route.common.concurrent_redundant_via_mode -value reserve_space
set_app_options -name route.common.post_detail_route_redundant_via_insertion -value off
source /usr/cad/ADFP/Executable_Package/Collaterals/Tech/APR/N16ADFP_APR_ICC2/N16ADFP_APR_ICC2_11M_Antenna.10a.tcl

# about 45 min
route_auto

save_block
save_block -as CHIP:rt_auto.design
save_lib

report_qor -summary
check_routes

# signal bumps: 6 um AP wires from the pads
source ./script/tcl/bump_signal.tcl

save_block
save_block -as CHIP:rt_rdl.design
save_lib

# Crosstalk is the main loss after routing, so route_opt needs SI and CCD. 20-30 min.
set_app_options -name time.si_enable_analysis -value true
set_app_options -name route_opt.flow.enable_ccd -value true
route_opt

save_block
save_block -as CHIP:ropt1.design
save_lib

# power-pad bumps and the 1.8 V IO supply
source ./script/tcl/bump_power_pad.tcl
check_pg_drc                            ;# 66560, all M4 inside the SRAMs
check_pg_connectivity -nets VDDPST

save_block
save_block -as CHIP:ropt1_pg.design
save_lib

# Four more rounds. The incremental route clears most of the DRC and antenna errors
# but costs some timing, so it runs before each route_opt.
foreach i {2 3 4 5} {
    route_detail -incremental true -initial_drc_from_input true
    route_opt
    save_block
    save_block -as CHIP:ropt$i.design
    save_lib
    report_qor -summary
    check_routes
}

# M6 "Forbidden Pitch" errors survive every pass: the M6 pads of the power vias are off the tracks.
# A blockage at each error moves the wire to another track (99 -> 6 last time).
proc block_m6_pitch {} {
    set e [open_drc_error_data zroute.err]
    foreach_in_collection x [filter_collection [get_drc_errors -error_data $e *] type_name=~Forb*] {
        create_routing_blockage -layers M6 -zero_spacing -name_prefix fpb -boundary [get_attribute $x bbox]
    }
}
block_m6_pitch
route_detail -incremental true
check_routes
block_m6_pitch

# The output pads alone take 0.57 ns, so CCD works on the IO paths. route_opt stops when a few
# sub-ps violations are left: tighten the uncertainty while it runs, then put it back.
proc set_uncertainty {setup hold} {
    foreach_in_collection s [all_scenarios] {
        current_scenario $s
        set_clock_uncertainty $setup -setup [all_clocks]
        set_clock_uncertainty $hold -hold [all_clocks]
    }
    current_scenario Mfunc:max
}
set_app_options -name ccd.targeted_ccd_path_groups -value {IN OUT}
foreach {i ccd} {6 true 7 true 8 false} {
    set_app_options -name route_opt.flow.enable_targeted_ccd_wns_optimization -value $ccd
    set_uncertainty 0.102 0.011
    route_detail -incremental true -initial_drc_from_input true
    route_opt
    set_uncertainty 0.10 0.01
    save_block
    save_block -as CHIP:ropt$i.design
    save_lib
    report_qor -summary
    check_routes
}

# Stop here and look at what is left. The last few errors need a manual ECO that depends on
# this run. When DRC and timing are clean, run 05_route_final.tcl.
