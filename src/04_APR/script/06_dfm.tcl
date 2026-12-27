# continues from the open route block
source ./script/tcl/create_fillers.tcl
connect_pg_net
set_voltage 1.62 -corners max -object_list VDDPST
set_voltage 1.98 -corners min -object_list VDDPST
remove_stdcell_fillers_with_violation
check_routes
check_legality

# net names on the AP bumps, VDD, VSS and VDDPST included (file only on the server)
source ./script/tcl/add_io_text_adfp.tcl
# the 6 unconnected bumps get an empty label
foreach_in_collection label [get_shapes -quiet -filter shape_type==text] {
    if {[get_attribute $label text] eq ""} {remove_shapes $label}
}
connect_pg_net -net VDDPST [get_pins */VDDPST]

# expected: PG DRC 66560 (M4 inside the SRAMs), 24 missing VIA5 on VDD, everything else 0
check_pg_drc
check_pg_connectivity
check_pg_missing_vias
check_lvs -max_errors 0
report_qor -summary

save_block
save_block -as CHIP:dfm.design
save_lib

# IR drop: supply points are not kept when a block is reopened, so set them on the bumps again.
# Without them only the 6 power pads feed the core and the drop reads about 90 mV.
current_scenario Mfunc:max
report_power
remove_virtual_pads -all
foreach_in_collection pin [get_pins -physical_context default_bump_array_*/BUMP] {
    set net [get_object_name [get_nets -quiet -of_objects $pin]]
    if {$net ne "VDD" && $net ne "VSS"} {continue}
    lassign [join [get_attribute $pin bbox]] x1 y1 x2 y2
    set_virtual_pad -net $net -layer AP -coordinate [list [expr {($x1+$x2)/2}] [expr {($y1+$y2)/2}]]
}
analyze_power_plan -nets {VDD VSS} -analyze_power -voltage 0.8
remove_virtual_pads -all
