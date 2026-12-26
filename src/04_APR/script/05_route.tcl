source ./script/tcl/common.tcl

# continues from the open cts_pg block
# setup uncertainty must be 0.10 here; place_opt ran with 0.14 and cts_setup.tcl restored 0.10
current_scenario Mfunc:max
report_clocks -skew

# 26 signal bump nets and the 20 _default_rdl_* nets of the power-pad bumps are routed on AP, not here
set bump_pin [get_pins -physical_context default_bump_array_*/BUMP]
set bump_all [get_nets -of_objects $bump_pin]
set bump_all [remove_from_collection $bump_all [get_nets {VDD VSS}]]
set bump_net [filter_collection $bump_all name!~_default_rdl_*]
remove_routes -nets $bump_all -global_route -detail_route
set_attribute $bump_all physical_status locked

# M11 belongs to the power straps and the bump landings
set_ignored_layers -max_routing_layer M10

check_routability

source $P/route_app_options.tcl
set_app_options -name route.common.concurrent_redundant_via_mode -value reserve_space
set_app_options -name route.common.post_detail_route_redundant_via_insertion -value off

source /usr/cad/ADFP/Executable_Package/Collaterals/Tech/APR/N16ADFP_APR_ICC2/N16ADFP_APR_ICC2_11M_Antenna.10a.tcl
save_step rt_setup

# about 45 min
route_auto
save_step rt_auto
redirect q6.log report_qor
redirect rc1.log check_routes

# signal bumps
source $P/bump_signal.tcl
save_step rt_rdl

# Crosstalk is the main loss after routing, so route_opt needs SI and CCD.
# Each pass takes 20-30 min.
set_app_options -name time.si_enable_analysis -value true
set_app_options -name route_opt.flow.enable_ccd -value true
route_opt
save_step ropt1

# VDDPST and the other power-pad bumps
source $P/bump_power_pad.tcl
save_step ropt1_pg

# route_opt leaves DRC and antenna errors; the incremental pass clears most of them
# but costs some timing, so it runs before the next route_opt
# on the R3 netlist three more rounds (ropt3-ropt5) took clk from -0.05/-3.20 to -0.01/-0.15 and DRC from 388 to 88
foreach i {2 3 4 5} {
    route_detail -incremental true -initial_drc_from_input true
    route_opt
    save_step ropt$i
    redirect qr$i.log report_qor
    redirect er$i.log check_routes
}

# About 100 M6 "Forbidden Pitch" errors survive every pass: the PG via pads on M6 are fixed and
# off the routing tracks, so a signal wire on the nearest track always violates.
# Blocking M6 at each error moves the wire to another track (99 -> 6 in one pass).
proc block_m6_pitch {} {
    set err_data [open_drc_error_data zroute.err]
    set pitch_err [filter_collection [get_drc_errors -error_data $err_data *] type_name=~Forb*]
    foreach_in_collection err $pitch_err {
        create_routing_blockage -layers M6 -zero_spacing -name_prefix fpb -boundary [get_attribute $err bbox]
    }
    return [sizeof_collection $pitch_err]
}
block_m6_pitch
redirect rdf.log {route_detail -incremental true}
redirect erf.log check_routes
save_step ropt5_fp

# OUT stays at -0.014 because the pad alone takes 0.57 ns, so only an earlier clock at the
# IO_REG output registers helps
block_m6_pitch
set_app_options -name route_opt.flow.enable_targeted_ccd_wns_optimization -value true
set_app_options -name ccd.targeted_ccd_path_groups -value OUT
route_detail -incremental true -initial_drc_from_input true
route_opt
save_step ropt6
redirect qr6.log report_qor
redirect er6.log check_routes

# route_opt stops with sub-ps leftovers, so tighten the uncertainty while it runs and restore it
# before measuring
proc set_uncertainty {setup hold} {
    set saved_scenario [current_scenario]
    foreach_in_collection scenario [all_scenarios] {
        current_scenario $scenario
        set_clock_uncertainty $setup -setup [all_clocks]
        set_clock_uncertainty $hold -hold [all_clocks]
    }
    current_scenario $saved_scenario
}
foreach {i ccd_on} {7 true 8 false} {
    set_uncertainty 0.102 0.011
    set_app_options -name route_opt.flow.enable_targeted_ccd_wns_optimization -value $ccd_on
    set_app_options -name ccd.targeted_ccd_path_groups -value {IN OUT}
    route_detail -incremental true -initial_drc_from_input true
    route_opt
    set_uncertainty 0.10 0.01
    save_step ropt$i
    redirect qr$i.log report_qor
    redirect er$i.log check_routes
}

# The last few errors need a manual ECO. Cell and net names belong to this run only:
# after a new synthesis, look at the remaining errors again and rewrite the file.
source $P/route_eco_r4.tcl
save_step eco5
redirect q_eco.log {report_qor -summary}
redirect er_eco.log check_routes

# check_pg_drc reports each M6 blockage as an illegal overlap, so drop them once routing is done
remove_routing_blockages [get_routing_blockages fpb*]

check_legality
check_pg_connectivity
check_pg_drc
check_lvs -max_errors 0
report_timing -significant_digits 4 > route_timing.log
report_timing -delay_type min -significant_digits 4 > route_timing_hold.log
save_step route

# a few ps of margin before the fillers go in
source $P/route_margin_r4.tcl
redirect er_route2.log check_routes
check_legality
save_step route2

# Redundant vias: every via reports "Un-mapped", so add_redundant_vias does nothing
# until via mappings are set. Do it last, after timing and DRC are clean.
#add_via_mapping -transform rotate -from {VIA12_1cut 1x1} -to {VIA12_2cut_P1 1x1}
#add_via_mapping -transform rotate -from {VIA23_1cut 1x1} -to {VIA23_2cut_P1 1x1}
#add_via_mapping -transform rotate -from {VIA34_1cut 1x1} -to {VIA34_2cut_P1 1x1}
#add_via_mapping -transform rotate -from {VIA45_1cut 1x1} -to {VIA45_2cut_P1 1x1}
#add_via_mapping -transform rotate -from {VIA56_1cut 1x1} -to {VIA56_2cut_P1 1x1}
#add_via_mapping -transform rotate -from {VIA67_1cut 1x1} -to {VIA67_2cut_P1 1x1}
#add_via_mapping -transform rotate -from {VIA78_1cut 1x1} -to {VIA78_2cut_P1 1x1}
#add_redundant_vias
