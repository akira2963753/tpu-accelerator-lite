source ./script/tcl/common.tcl

# continues from the open route2 block
source $P/create_fillers.tcl
connect_pg_net
set_pad_voltage
remove_stdcell_fillers_with_violation

redirect er_dfm.log check_routes
check_legality
report_timing -significant_digits 4 > dfm_filler_timing.log
report_timing -delay_type min -significant_digits 4 > dfm_filler_timing_hold.log
save_step dfm0

# Labels every bump with its net on TEXT_AP, VDD, VSS and VDDPST included, so the old
# fixed-coordinate TEXT4/TEXT5 labels are not needed (file only on the server).
source $P/add_io_text_adfp.tcl
# the 12 unconnected bumps get an empty label
foreach_in_collection label [get_shapes -quiet -filter shape_type==text] {
    if {[get_attribute $label text] eq ""} {remove_shapes $label}
}
connect_pg_net -net VDDPST [get_pins */VDDPST]

# expected: PG DRC 66,560 (M4 inside the SRAMs), 24 missing VIA5 on VDD, everything else 0
check_pg_drc
check_pg_connectivity
check_pg_missing_vias
check_lvs -max_errors 0

report_power > final_power.log
report_timing -significant_digits 4 > final_timing.log
report_timing -delay_type min -significant_digits 4 > final_timing_hold.log
report_qor -summary
save_step dfm

# Supply points are not kept when a block is reopened. Without them only the 6 power pads feed
# the core and the drop reads about 90 mV, so put them back on the connected bumps first.
current_scenario Mfunc:max
remove_virtual_pads -all
foreach_in_collection pin [get_pins -physical_context default_bump_array_*/BUMP] {
    set net [get_object_name [get_nets -quiet -of_objects $pin]]
    if {$net ne "VDD" && $net ne "VSS"} {continue}
    lassign [join [get_attribute $pin bbox]] x1 y1 x2 y2
    set_virtual_pad -net $net -layer AP -coordinate [list [expr {($x1+$x2)/2}] [expr {($y1+$y2)/2}]]
}
redirect ir_dfm.log {analyze_power_plan -nets {VDD VSS} -analyze_power -voltage 0.8}
remove_virtual_pads -all
