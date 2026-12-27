report_clocks -skew
check_design -checks pre_clock_tree_stage

# cts_setup.tcl also sets the uncertainty back to 0.10 setup / 0.01 hold
source ./script/tcl/cts_setup.tcl
source ./script/tcl/cts_app_options.tcl
remove_ideal_network -all

# The 8 FFs that drive the output pads need an earlier clock to pay for the pad delay (0.6 ns).
# These values come on top of the 0.19-0.25 ns that place_opt already gives them.
set out_ck [get_pins -of_objects [get_cells u_IO_REG_pad_*_reg*] -filter name==CP]
set_clock_balance_points -clock clk -balance_points $out_ck -corners max -delay 0.07
set_clock_balance_points -clock clk -balance_points $out_ck -corners min -delay 0.05

# CCD must not move the IO reference latency
set_app_options -name ccd.adjust_io_clock_latency -value false
set_app_options -name ccd.timing_effort -value high

# about 40 min
clock_opt -to build_clock

save_block
save_block -as CHIP:cts_bld.design
save_lib

# about 1 h 40 min; synthesize_clock_trees -postroute afterwards makes setup and hold worse
clock_opt -from route_clock -to final_opto

save_block
save_block -as CHIP:cts_opt.design
save_lib

# connect_pg_net clears the pad voltage
connect_pg_net
set_voltage 1.62 -corners max -object_list VDDPST
set_voltage 1.98 -corners min -object_list VDDPST

check_legality
check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none
report_qor -summary
report_clock_qor
report_timing -significant_digits 4 > ./rpt_icc2/cts_timing.rpt
report_timing -delay_type min -significant_digits 4 > ./rpt_icc2/cts_timing_hold.rpt

save_block
save_block -as CHIP:cts.design
save_lib

# narrower M2 rails, for the spacing to the M2 inside the cells
source ./script/tcl/m2_rail.tcl

save_block
save_block -as CHIP:cts_m2.design
save_lib

# M11 straps and bump vias
source ./script/tcl/pg_bump.tcl
set_voltage 1.62 -corners max -object_list VDDPST
set_voltage 1.98 -corners min -object_list VDDPST
check_pg_drc                            ;# 66560, all M4 inside the SRAMs
check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none

save_block
save_block -as CHIP:cts_pg.design
save_lib

# IR drop at 125C, fed by the connected bumps. The supply points are for this analysis only.
current_scenario Mfunc:max
remove_virtual_pads -all
set_bump_supply VDD $vdd_bump
set_bump_supply VSS $vss_bump
analyze_power_plan -nets {VDD VSS} -analyze_power -voltage 0.8
remove_virtual_pads -all
