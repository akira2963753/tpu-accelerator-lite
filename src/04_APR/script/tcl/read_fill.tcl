# Read the ICV metal fill back so that extraction sees it. signoff_create_metal_fill reports success
# with this runset but puts nothing in the design.
# usage: set FILL icv/b1/BEOL.gds; source ./script/tcl/read_fill.tcl
# Map format is "tool_layer gds_layer:datatype". Datatypes come from the layer table that
# read_fill_from_stream prints.
set f [open fill_in_map w]
foreach {n datatypes} {
    1 {2 3 8 9}
    2 {72 73 78 79}
    3 {72 73 78 79}
    4 {151 157}
    5 {246 248}
    6 {241 247}
    7 {246 248}
    8 {21 27}
    9 {21 27}
    10 81
    11 81
} {
    set layer [get_attribute [get_layers M$n] layer_number]
    foreach datatype $datatypes {puts $f "$layer [expr {30+$n}]:$datatype"}
}
close $f

# the "unsupported usage_type use_all" warnings are harmless
read_fill_from_stream -gds $FILL -layer_map fill_in_map -merge_action replace_all
set_extraction_options -real_metalfill_extraction floating
update_timing -full
report_qor -summary
