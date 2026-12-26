# macro_place.txt: name orientation x y
unset -nocomplain a
set mf "is_hard_macro && !is_physical_only"
foreach_in_collection c [get_cells -hier -filter $mf] {
set a([string map {/ _} [get_object_name $c]]) $c
}
set h [open ./script/tcl/macro_place.txt]
while {[gets $h l] >= 0} {
lassign $l n o x y
set c $a([string map {/ _} $n])
set_attribute $c orientation $o
set_attribute $c origin "$x $y"
}
close $h
