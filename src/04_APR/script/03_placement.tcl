source ./script/tcl/common.tcl

# continues from the open design_planning block
set_pad_voltage
report_pvt

source $P/add_tie.tcl
#source $P/place_app_options.tcl

set_app_options -name place.legalize.enable_advanced_legalizer -value false
set_app_options -name place.legalize.enable_advanced_prerouted_net_check -value false

# keep the IO reference latency fixed; CCD would lower it for rst_n and OUT
set_app_options -name ccd.adjust_io_clock_latency -value false

# Tighten setup (SDC value is 0.10) for place_opt to leave room for routed crosstalk.
# cts_setup.tcl sets it back to 0.10, so CTS does not see the extra margin.
current_scenario Mfunc:max
set_clock_uncertainty -setup 0.14 [get_clocks clk]
report_clocks -skew

# about 3 h
# no refine_placement/legalize_placement afterwards: they made timing worse
place_opt
save_step place_opt

# connect the cells added by place_opt
connect_pg_net
set_pad_voltage

# checks
check_legality
check_pg_conn
report_congestion
report_qor -summary
report_timing > place_timing.log
report_power

save_step placement
