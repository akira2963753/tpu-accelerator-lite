# Run after 02. Writes name, net and centre of every bump for the bump scripts of 04 and 05.
set f [open ./rpt_icc2/bump_map.txt w]
foreach_in_collection pin [get_pins -physical_context default_bump_array_*/BUMP] {
    lassign [join [get_attribute $pin bbox]] x1 y1 x2 y2
    set net [get_object_name [get_nets -quiet -of_objects $pin]]
    puts $f [format "%s %s %.3f %.3f" [get_object_name $pin] [expr {$net eq "" ? "-" : $net}] [expr {($x1+$x2)/2.0}] [expr {($y1+$y2)/2.0}]]
}
close $f
