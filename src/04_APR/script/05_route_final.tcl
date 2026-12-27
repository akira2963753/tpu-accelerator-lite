# run after the manual ECO, when check_routes and the timing are clean
# check_pg_drc reports the M6 blockages as illegal overlaps, so remove them first
remove_routing_blockages [get_routing_blockages fpb*]

check_legality
check_routes
check_pg_connectivity -nets {VDD VSS VDDPST}
check_pg_drc                            ;# 66560, all M4 inside the SRAMs
check_lvs -max_errors 0
report_qor -summary
report_timing -significant_digits 4 > ./rpt_icc2/route_timing.rpt
report_timing -delay_type min -significant_digits 4 > ./rpt_icc2/route_timing_hold.rpt

save_block
save_block -as CHIP:route.design
save_lib
