# fixed core size keeps the die identical when the netlist changes
initialize_floorplan -control_type core -side_length {1351.530 1351.296} -honor_pad_limit -core_offset {233.864}
create_io_ring -name ioring -corner_height 78.864

source ./script/tcl/create_corner_pad.tcl
source ./script/tcl/create_power_pad.tcl
set_signal_io_constraints -file ./CHIP.io

# 11 x 11 = 121 bumps. CB2_FC.S.1: pitch 150 - opening 60 = 90 um spacing
create_bump_array -lib_cell PAD80APB_LF_BU -delta {150 150} -origin {119.616 119.616}
place_io
create_io_filler_cells -reference_cells {PFILLER10080 PFILLER01008 PFILLER00048 PFILLER00001} -overlap_cells PFILLER00001
check_io_placement                      ;# No violation has been found
set_fixed_objects [get_cells -hier -filter "is_io==true"]

save_block
save_block -as CHIP:die_init.design
save_lib

set all_macros [get_cells -hierarchical -filter "is_hard_macro && !is_physical_only"]
create_keepout_margin -type hard -outer {3 3 3 3} $all_macros
create_keepout_margin -type hard_macro -outer {10 10 10 10} $all_macros
create_keepout_margin -type routing_blockage -outer {1 1 1 1} -layers {M4 M5} $all_macros
source ./script/tcl/macro_app_options.tcl

# first run used: create_placement -floorplan; now reuse its 160 SRAM locations
source ./script/tcl/place_macros.tcl
check_finfet_grid                       ;# No violation found
set_fixed_objects $all_macros

source ./script/tcl/create_boundary_cells.tcl
source ./script/tcl/create_tap_cells.tcl

save_block
save_block -as CHIP:before_pns.design
save_lib

source ./script/tcl/pns.tcl

# the automatic value (0.60) packs the cells in the centre and causes congestion
set_app_options -name place.coarse.max_density -value 0.35
create_placement
#report_congestion -rerun_global_router

save_block
save_block -as CHIP:design_planning.design
save_lib

# 6 core power pads only, 125C; last run: VDD 86.1 mV, VSS 89.5 mV
analyze_power_plan -nets {VDD VSS} -analyze_power -voltage 0.8