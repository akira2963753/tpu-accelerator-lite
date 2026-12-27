# Procs for the manual ECO after 05 and after the metal fill. Source it once per session.
# usage: set eco {}; <changes>; legalize_and_route
set LIB_STD N16ADFP_StdCell
set eco {}

# On every path below the slack limit, swap the slowest SVT combinational cell to LVT.
# Same footprint, so placement and routing do not change.
proc swap_slowest {slack} {
    set cells {}
    foreach_in_collection path [get_timing_paths -max_paths 9000 -slack_lesser_than $slack] {
        set worst {}
        set worst_delay 0
        set last 0
        foreach_in_collection point [get_attribute $path points] {
            set arrival [get_attribute $point arrival]
            set pin [get_attribute $point object]
            if {[get_attribute $pin object_class] == "pin" && [get_attribute $pin direction] == "out"} {
                set cell [get_cells -of_objects $pin]
                set ref [get_attribute $cell ref_name]
                if {![get_attribute $cell is_sequential] && [string match *P90 $ref] && $arrival-$last > $worst_delay} {
                    set worst $cell
                    set worst_delay [expr {$arrival-$last}]
                }
            }
            set last $arrival
        }
        if {$worst != ""} {append_to_collection -unique cells $worst}
    }
    foreach_in_collection cell $cells {
        size_cell $cell $::LIB_STD/[get_attribute $cell ref_name]LVT
    }
    puts "swapped to LVT: [sizeof_collection $cells]"
}

# Buffers along a long net. Far end first: each one goes right behind the driver.
proc add_repeaters {pin points {ref BUFFD8BWP16P90LVT}} {
    foreach {x y} $points {
        set cell [add_buffer -lib_cell $::LIB_STD/$ref [get_pins $pin]]
        set_cell_location -coordinates "$x $y" $cell
        append_to_collection ::eco $cell
    }
}
proc resize {cell ref} {
    size_cell [get_cells $cell] $::LIB_STD/$ref
    append_to_collection ::eco [get_cells $cell]
}

# Hold buffer at the endpoint: SVT with more than 60 ps of setup slack, LVT (faster) from 30 ps.
# Read every slack first: a query after add_buffer updates the timing of the whole chip.
proc fix_hold {limit} {
    set slow_pins {}
    set fast_pins {}
    foreach_in_collection path [get_timing_paths -delay_type min -max_paths 900 -slack_lesser_than $limit] {
        set pin [get_attribute $path endpoint]
        set setup_slack [get_attribute [get_timing_paths -to $pin] slack]
        if {$setup_slack > 0.06} {
            append_to_collection -unique slow_pins $pin
        } elseif {$setup_slack > 0.03} {
            append_to_collection -unique fast_pins $pin
        } else {
            puts "hold not fixed: [get_object_name $pin] setup slack $setup_slack"
        }
    }
    foreach_in_collection pin $slow_pins {
        append_to_collection ::eco [add_buffer -lib_cell $::LIB_STD/BUFFD2BWP20P90 $pin]
    }
    foreach_in_collection pin $fast_pins {
        append_to_collection ::eco [add_buffer -lib_cell $::LIB_STD/BUFFD2BWP20P90LVT $pin]
    }
}

# max_transition and max_capacitance after the fill: weak cells on long wires, so put a buffer
# beside the driver. Clock and tie cells are skipped.
proc fix_slow_nets {} {
    redirect -variable report {report_constraints -all_violators -max_transition -max_capacitance}
    set drivers {}
    foreach {line pin} [regexp -all -inline -line {^\s+PIN : (\S+)} $report] {
        set net [get_nets -of_objects [get_pins $pin]]
        set driver [get_pins -leaf -of_objects $net -filter direction==out]
        if {[get_attribute $net net_type] eq "clock"} {continue}
        if {[string match TIE* [get_attribute [get_cells -of_objects $driver] ref_name]]} {continue}
        append_to_collection -unique drivers $driver
    }
    foreach_in_collection driver $drivers {
        append_to_collection ::eco [add_buffer -lib_cell $::LIB_STD/BUFFD8BWP16P90LVT $driver]
    }
    puts "slow nets: [sizeof_collection $drivers]"
}

# With fillers in the block, only the ones in the way are removed.
proc legalize_and_route {} {
    place_eco_cells -cells $::eco -legalize_only -legalize_mode minimum_physical_impact \
        -remove_filler_references [get_lib_cells N16ADFP_StdCell/FILL*BWP16P90*]
    connect_pg_net
    set_voltage 1.62 -corners max -object_list VDDPST
    set_voltage 1.98 -corners min -object_list VDDPST
    route_eco -reuse_existing_global_route true
    check_routes
    update_timing -full
    report_qor -summary
}
