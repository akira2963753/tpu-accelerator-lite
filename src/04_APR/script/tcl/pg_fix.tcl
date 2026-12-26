# remove PG vias/shapes that break DRC; run check_pg_drc first
set E DRC_report_by_check_pg_drc
proc err f {
    open_drc_error_data $::E
    get_drc_errors -error_data $::E -filter $f
}
proc box o {join [get_attribute $o bbox]}
proc at {how c b} {
    get_objects_by_location -quiet -classes $c -$how $b
}
proc size o {
    lassign [box $o] a b c d
    list [expr $c-$a] [expr $d-$b]
}
proc lay o {
    set l [get_attribute -quiet $o cut_layer_names]
    if {$l eq ""} {set l [get_attribute $o layer_name]}
    set l
}
# pv: vias to remove, ps: shapes to remove
proc add {v o} {append_to_collection -unique ::$v $o}
proc clr {} {set ::pv {}; set ::ps {}}
proc cnt {} {puts "[sizeof_collection $::pv] [sizeof_collection $::ps]"}
proc del {} {
    catch {close_drc_error_data -force $::E}
    if {[sizeof_collection $::pv]} {remove_vias $::pv}
    if {[sizeof_collection $::ps]} {remove_shapes $::ps}
}
# after M5-M8 straps: slivers at the SRAM edges
proc find_strap {} {
    clr
    foreach_in_collection e [err type_name=~Insuff*] {
        set b [get_attribute $e bbox]
        set x [lindex [join $b] 0]
        foreach_in_collection o [at intersect {via shape} $b] {
            lassign [size $o] w h
            set l [lay $o]
            if {$x>549 && $x<551} {
                if {$l in {VIA4 VIA5} && $w<0.15} {add pv $o}
            } elseif {$h<0.3 && $w<1.2} {
                if {$l in {VIA4 VIA5 VIA6}} {add pv $o}
                if {$l in {M5 M6}} {add ps $o}
            }
        }
    }
    foreach_in_collection v [copy_collection $::pv] {
        lassign [box $v] a b c d
        if {$d-$b<0.3} {
            set p "[expr $a-0.1] [expr $b-0.1]"
            set q "[expr $c+0.1] [expr $d+0.1]"
            add pv [at touching via [list $p $q]]
            add ps [at touching shape [list $p $q]]
        }
    }
    cnt
}
# after rails, pass 1: VIA1 at the SRAM edges
proc find_rail1 {} {
    clr
    foreach_in_collection e [err type_name!~*Spacing*] {
        set o [at intersect via [get_attribute $e bbox]]
        add pv [filter_collection $o cut_layer_names==VIA1]
    }
    cnt
}
# after rails, pass 2: leftover VIA1 and M2 patches
proc find_rail2 {} {
    clr
    foreach_in_collection e [err error_info!~*Preferred-Fat*] {
        foreach_in_collection o [at intersect {via shape} [get_attribute $e bbox]] {
            lassign [size $o] w h
            if {$w<0.25 && $h<0.1} {
                if {[lay $o] eq "VIA1"} {add pv $o}
                if {[lay $o] eq "M2"} {add ps $o}
            }
        }
    }
    cnt
}
