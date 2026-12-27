# M2 rails at 0.09 um count as wide metal and break the spacing to the M2 inside the cells
# (234k errors, mostly FFs). At 0.064 um the normal spacing rule applies.
source ./script/tcl/pg_fix.tcl
set rail [get_shapes -of_objects [get_nets {VDD VSS}] -filter {layer_name==M2 && shape_type==path && width==0.09}]
set_attribute -quiet $rail width 0.064

# the narrower rails uncover small VIA1/M2 patches at the rail ends beside the SRAMs
check_pg_drc
find_rail2
del
check_pg_drc        ;# only the 66560 M4 baseline should be left
check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none
