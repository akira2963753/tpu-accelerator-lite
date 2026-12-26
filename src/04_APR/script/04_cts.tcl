source ./script/tcl/common.tcl

# continues from the open placement block
report_clocks -skew
check_design -checks pre_clock_tree_stage

source $P/cts_setup.tcl
source $P/cts_app_options.tcl
remove_ideal_network -all

# The 8 FFs that drive the output pads need an earlier clock to pay for the pad delay (0.6 ns).
# With the IO reference latency fixed, place_opt already gives them CCD offsets of 0.19-0.25 ns.
# These values come on top of those offsets; larger ones overshoot and break the paths into the FFs.
set out_ck [get_pins -of_objects [get_cells u_IO_REG_pad_*_reg*] -filter name==CP]
set_clock_balance_points -clock clk -balance_points $out_ck -corners max -delay 0.07
set_clock_balance_points -clock clk -balance_points $out_ck -corners min -delay 0.05
redirect bp.log report_clock_balance_points

# rst_n only reaches the 2 synchronizer FFs, so it needs no path group of its own.
# Keep the IO reference latency fixed so CCD does not trade IN against OUT.
set_app_options -name ccd.adjust_io_clock_latency -value false
set_app_options -name ccd.timing_effort -value high

# about 40 min
clock_opt -to build_clock
save_step cts_bld
redirect c2.log report_clock_qor
redirect q4.log report_qor

# about 1 h 40 min
# no synthesize_clock_trees -postroute afterwards: it made setup and hold worse
clock_opt -from route_clock -to final_opto
save_step cts_opt
redirect c3.log report_clock_qor
redirect q5.log report_qor

connect_pg_net
set_pad_voltage

# checks
check_legality
check_pg_conn
report_qor -summary
report_timing -significant_digits 4 > cts_timing.log
report_timing -delay_type min -significant_digits 4 > cts_timing_hold.log
report_clock_timing -type skew

save_step cts

# M2 rail spacing
source $P/m2_rail.tcl
save_step cts_m2

# M11 straps and bump vias
source $P/pg_bump.tcl
set_pad_voltage
close_drc_error_data -force $E
check_pg_drc
check_pg_conn
save_step cts_pg

# IR drop at 125C with the supply on the connected bumps
current_scenario Mfunc:max
remove_virtual_pads -all
set_bump_supply VDD $vdd_bump
set_bump_supply VSS $vss_bump
redirect ir4.log {analyze_power_plan -nets {VDD VSS} -analyze_power -voltage 0.8}
# do not save after this: the supply points are for the analysis only
