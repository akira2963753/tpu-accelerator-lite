# Same rules as create_stdcell_fillers_MVT.tcl on the server, but with an explicit list from large to
# small. A wildcard list is used in alphabetical order (16, 1, 2, 3 ...) and gives 3.07 M FILL1.
proc filler_list {vt} {
    set cells {}
    foreach size {64 32 16 8 4 3 2 1} {lappend cells N16ADFP_StdCell/FILL${size}BWP16P90$vt}
    return $cells
}

set_cell_vt_type -lib_cells "*/*P90" -vt_type default
set_cell_vt_type -lib_cells "*/*LVT" -vt_type vtTypelvt
set_vt_filler_rule -vt_type {default default} -filler_cells [filler_list ""]
set_vt_filler_rule -vt_type {default vtTypelvt} -filler_cells [filler_list ""]
set_vt_filler_rule -vt_type {vtTypelvt default} -filler_cells [filler_list ""]
set_vt_filler_rule -vt_type {vtTypelvt vtTypelvt} -filler_cells [filler_list LVT]
create_vtcell_fillers

# The first gap that breaks the minimum VT width rule stops the whole command, so look for
# "skipping the location" in the log. In this run a 2-site gap sat between a 3-site LVT cell and
# a 3-site SVT cell; making the SVT one LVT joins it to the next LVT cell.
size_cell u_TOP_u_TPU_u_RSA/U17853 N16ADFP_StdCell/INVD1BWP20P90LVT
create_stdcell_fillers -lib_cells [filler_list LVT]
