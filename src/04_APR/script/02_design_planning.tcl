# continues in the session of 01_design_setup.tcl
# fixed core size keeps the die identical when the netlist changes
initialize_floorplan -control_type core -side_length {1351.530 1351.296} -honor_pad_limit -core_offset {233.864}
create_io_ring -name ioring -corner_height 78.864

source $P/create_corner_pad.tcl
source $P/create_power_pad.tcl
set_signal_io_constraints -file ./CHIP.io

create_bump_array -lib_cell PAD80APB_LF_BU -delta {120 120} -origin {79.104 79.104}
place_io
create_io_filler_cells -reference_cells {PFILLER10080 PFILLER01008 PFILLER00048 PFILLER00001} -overlap_cells PFILLER00001
check_io_placement
set_fixed_objects [get_cells -hier -filter "is_io==true"]

save_step die_init

set all_macros [get_cells -hierarchical -filter "is_hard_macro && !is_physical_only"]
create_keepout_margin -type hard -outer {3 3 3 3} $all_macros
create_keepout_margin -type hard_macro -outer {10 10 10 10} $all_macros
create_keepout_margin -type routing_blockage -outer {1 1 1 1} -layers {M4 M5} $all_macros
source $P/macro_app_options.tcl

# first run used: create_placement -floorplan; now reuse its SRAM locations
source $P/place_macros.tcl
check_finfet_grid
set_fixed_objects $all_macros

source $P/create_boundary_cells.tcl
source $P/create_tap_cells.tcl

save_step before_pns

source $P/pns.tcl

# the automatic value (0.60) packs the cells in the centre and causes congestion
set_app_options -name place.coarse.max_density -value 0.35
create_placement
#report_congestion -rerun_global_router

save_step design_planning

# IR drop with the 6 core power pads only (125C): VDD 89.9 mV, VSS 83.3 mV
redirect -tee ir.log {analyze_power_plan -nets {VDD VSS} -analyze_power -voltage 0.8}
# add_virtual_pad.tcl (server) also feeds the centre bumps: VDD 4.3 mV, VSS 3.4 mV.
# Ideal only, do not save the block after sourcing it. The real M11 straps and bump vias
# are added after CTS by pg_bump.tcl.
