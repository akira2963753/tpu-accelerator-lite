# pads and fillers have VDDPST pins that connect_pg_net does not know
connect_supply_net VDDPST -ports [get_object_name [get_pins -physical_context */VDDPST]]
connect_pg_net
# IO pad supply is 1.8 V +/-10%; connect_pg_net clears it
set_voltage 1.62 -corners max -object_list VDDPST
set_voltage 1.98 -corners min -object_list VDDPST
report_pvt

###############################
# create power ring
###############################
create_pg_ring_pattern ring_pattern_3_4 \
    -nets {VDD VSS} \
    -horizontal_layer M4 -vertical_layer M3 \
    -horizontal_width {2} -vertical_width {2} \
    -horizontal_spacing {2} -vertical_spacing {2} \
    -corner_bridge true

set_pg_strategy Strategy_ring_3_4 -core -pattern {{name : ring_pattern_3_4}{nets : {VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD}}{offset : {15 15}}}

create_pg_ring_pattern ring_pattern_5_6 \
    -nets {VDD VSS} \
    -horizontal_layer M6 -vertical_layer M5 \
    -horizontal_width {2} -vertical_width {2} \
    -horizontal_spacing {2} -vertical_spacing {2} \
    -corner_bridge true

set_pg_strategy Strategy_ring_5_6 -core -pattern {{name : ring_pattern_5_6}{nets : {VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD}}{offset : {15 15}}}

create_pg_ring_pattern ring_pattern_7_8 \
    -nets {VDD VSS} \
    -horizontal_layer M8 -vertical_layer M7 \
    -horizontal_width {2} -vertical_width {2} \
    -horizontal_spacing {2} -vertical_spacing {2} \
    -corner_bridge true

set_pg_strategy Strategy_ring_7_8 -core -pattern {{name : ring_pattern_7_8}{nets : {VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD VSS VDD}}{offset : {15 15}}}

compile_pg -strategies {Strategy_ring_3_4 Strategy_ring_5_6 Strategy_ring_7_8}

###############################
# connect power pad to power ring
###############################
create_pg_macro_conn_pattern iopg_pattern_v -pin_conn_type scattered_pin -nets {VSS VDD} -layers {M3 M2} -pin_layers {M2}
create_pg_macro_conn_pattern iopg_pattern_h -pin_conn_type scattered_pin -nets {VSS VDD} -layers {M2 M1} -pin_layers {M2}
set_app_options -name plan.pgroute.treat_pad_as_macro -value true
set iopgs [get_cells core*]

set_pg_strategy Strategy_iopg_v -macros {core_power1 core_power2 core_power3 core_power4 core_power5 core_power6} -pattern {{name : iopg_pattern_v}{nets : {VDD VSS}}} -extension {{{stop : 168.888}}}
set_pg_strategy Strategy_iopg_h -macros {core_power1 core_power2 core_power3 core_power4 core_power5 core_power6} -pattern {{name : iopg_pattern_h}{nets : {VDD VSS}}} -extension {{{stop : 168.888}}}
compile_pg -strategies {Strategy_iopg_v Strategy_iopg_h}

create_pg_macro_conn_pattern iopg_pattern_v2 -pin_conn_type scattered_pin -nets {VSS VDD} -layers {M2 M3} -pin_layers {M3}
create_pg_macro_conn_pattern iopg_pattern_h2 -pin_conn_type scattered_pin -nets {VSS VDD} -layers {M4 M5} -pin_layers {M4}

set_pg_strategy Strategy_iopg_v2 -macros {core_power1 core_power2 core_power3 core_power4 core_power5 core_power6} -pattern {{name : iopg_pattern_v2}{nets : {VDD VSS}}} -extension {{{stop : 168.888}}}
set_pg_strategy Strategy_iopg_h2 -macros {core_power1 core_power2 core_power3 core_power4 core_power5 core_power6} -pattern {{name : iopg_pattern_h2}{nets : {VDD VSS}}} -extension {{{stop : 168.888}}}
compile_pg -strategies {Strategy_iopg_v2 Strategy_iopg_h2}

save_block
save_block -as CHIP:before_create_straps.design
save_lib

####################################
# create power straps
####################################
set row_h [get_attribute [get_site_defs unit] height]
set straps_pitch [expr $row_h * 2 * 7]

create_pg_mesh_pattern mesh_pattern_5_8 -layers {{{vertical_layer : M5} {width : 1} {spacing : 1} {pitch : 8.064} {trim : true}} {{horizontal_layer : M6} {width : 1} {spacing : 1} {pitch : 8.064} {trim : true}} {{vertical_layer : M7} {width : 1} {spacing : 1} {pitch : 8.064} {trim : true}} {{horizontal_layer : M8} {width : 1} {spacing : 1} {pitch : 8.064} {trim : true}}}
set_pg_strategy Strategy_5_8 -core -pattern {{name : mesh_pattern_5_8}{nets : {VSS VDD}}} -extension {{{nets : {VSS VDD}}{stop : outermost_ring}}}
set_pg_strategy_via_rule via_rule_5_8 -via_rule {{{{macro_pins : all}}{via_master : default}}{{{existing : ring}}{via_master : default}}}
compile_pg -strategies Strategy_5_8 -via_rule via_rule_5_8

###############################
# extra VDD straps for SRAMs whose VDD pins miss the 8.064 pitch
###############################
foreach x {409.240 562.456 788.248 812.440 941.464 1005.976 1030.168 1255.960 1384.984 1409.176} {
    foreach l {M5 M7} {
        create_pg_strap -layer $l -direction vertical -width 1.000 -net VDD -start $x -stop $x -extend_low core -extend_high core -tag vddfix
    }
}
check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none

# clean DRC at the SRAM edges; baseline is 66560 M4 spacings inside the SRAMs
source ./script/tcl/pg_fix.tcl
check_pg_drc -ignore_std_cells
find_strap          ;# 444 vias, 601 shapes
del
check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none
check_pg_drc -ignore_std_cells

save_block
save_block -as CHIP:before_create_rails.design
save_lib

###############################
# create power rails
###############################
set macros [get_cell -hier -filter "is_hard_macro"]

create_pg_std_cell_conn_pattern rail_pattern -layers {M1 M2}
set_pg_strategy power_rails -core -pattern {{name : rail_pattern}{nets : {VSS VDD}}} \
-blockage {macros_with_keepout : $macros} \
-extension {{{nets : {VSS VDD}}{stop : outermost_ring}}}

set_pg_strategy_via_rule via_rule_1_5 -via_rule {{{{existing : ring}{nets : {VDD VSS}}{layers : {M1 M2 M3 M4 M5 M6 M7 M8}}}{via_master : default}}{{{existing : strap}{nets : {VDD VSS}}{layers : {M1 M2 M3 M4 M5}}}{via_master : default}}}
compile_pg -strategies power_rails -via_rule via_rule_1_5

check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none
check_pg_drc -ignore_std_cells
find_rail1          ;# 970 VIA1
del
check_pg_drc -ignore_std_cells
find_rail2          ;# 970 VIA1, 2910 M2 shapes
del
check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none
check_pg_drc -ignore_std_cells

save_block
save_block -as CHIP:pns.design
save_lib

###############################
# M9/M10 mesh: halves the IR drop
###############################
create_pg_mesh_pattern mesh_pattern_9_10 -layers {{{vertical_layer : M9} {width : 2} {spacing : 2} {pitch : 8.064} {trim : true}} {{horizontal_layer : M10} {width : 2} {spacing : 2} {pitch : 8.064} {trim : true}}}
set_pg_strategy Strategy_9_10 -core -pattern {{name : mesh_pattern_9_10}{nets : {VSS VDD}}} -extension {{{nets : {VSS VDD}}{stop : outermost_ring}}}
set_pg_strategy_via_rule via_rule_9_10 -via_rule {{{{existing : ring}{nets : {VDD VSS}}{layers : {M8}}}{via_master : default}}{{{existing : strap}{nets : {VDD VSS}}{layers : {M8}}}{via_master : default}}}
compile_pg -strategies Strategy_9_10 -via_rule via_rule_9_10

check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none
check_pg_missing_vias -nets {VDD VSS}   ;# 24 on VDD VIA5
check_pg_drc -ignore_std_cells          ;# 66560, all M4 inside the SRAMs

save_block
save_block -as CHIP:pns_m9m10.design
save_lib
