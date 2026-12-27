# IO pad supply is 1.8 V +/-10%
set_voltage 1.62 -corners max -object_list VDDPST
set_voltage 1.98 -corners min -object_list VDDPST
report_pvt

source ./script/tcl/add_tie.tcl
set_app_options -name place.legalize.enable_advanced_legalizer -value false
set_app_options -name place.legalize.enable_advanced_prerouted_net_check -value false
# CCD must not move the IO reference latency
set_app_options -name ccd.adjust_io_clock_latency -value false

# 0.14 leaves room for crosstalk; CTS sets it back to 0.10
current_scenario Mfunc:max
set_clock_uncertainty -setup 0.14 [get_clocks clk]
report_clocks -skew

# about 3 h; refine_placement afterwards makes timing worse
place_opt

save_block
save_block -as CHIP:place_opt.design
save_lib

# connect_pg_net clears the pad voltage
connect_pg_net
set_voltage 1.62 -corners max -object_list VDDPST
set_voltage 1.98 -corners min -object_list VDDPST

check_legality
check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none
report_congestion
report_qor -summary
report_timing > ./rpt_icc2/place_timing.rpt
report_power

save_block
save_block -as CHIP:placement.design
save_lib
