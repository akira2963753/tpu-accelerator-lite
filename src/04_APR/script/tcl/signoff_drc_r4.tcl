# Fixes for the ICV signoff DRC, starting from the stream block. Coordinates are specific to this run.
set COLLATERALS /usr/cad/ADFP/Executable_Package/Collaterals
set DRC_RULES {M*.EN.* VIA*.EN.* AP.* G.2*}
set VIA_RULES {M7.EN.31.* VIA3.EN.31.* VIA5.EN.31.*}

set_app_options -name signoff.check_drc.runset -value $COLLATERALS/Tech/DRC/N16ADFP_DRC_ICV/LOGIC_TopMr_DRC/N16ADFP_DRC_ICV_11M.11_1a.encrypt
set_app_options -name signoff.physical.layer_map_file -value stream_out_map
set_app_options -name signoff.physical.merge_stream_files -value [list \
    $COLLATERALS/IP/stdcell/N16ADFP_StdCell/GDS/N16ADFP_StdCell.gds \
    $COLLATERALS/IP/stdio/N16ADFP_StdIO/GDS/N16ADFP_StdIO.gds \
    $COLLATERALS/IP/bondpad/N16ADFP_BondPad/GDS/N16ADFP_BondPad.gds \
    $COLLATERALS/IP/sram/N16ADFP_SRAM/GDS/N16ADFP_SRAM_100a.gds \
]

proc run_signoff_check {run_dir} {
    global DRC_RULES
    set_app_options -name signoff.check_drc.run_dir -value $run_dir
    signoff_check_drc -select_rules $DRC_RULES
}

proc run_signoff_fix {check_dir run_dir loops} {
    global VIA_RULES
    set_app_options -name signoff.fix_drc.init_drc_error_db -value $check_dir
    set_app_options -name signoff.fix_drc.run_dir -value $run_dir
    signoff_fix_drc -max_number_repair_loop $loops -select_rules $VIA_RULES
}

# Push VIA6 away from a spot: block it, repair locally, unblock.
proc move_via6 {points half_width} {
    foreach {x y} $points {
        create_routing_blockage -name_prefix VB -layers VIA6 -boundary [list \
            [list [expr {$x-$half_width}] [expr {$y-0.04}]] \
            [list [expr {$x+$half_width+0.04}] [expr {$y+0.08}]]]
    }
    check_routes
    route_detail -incremental true -initial_drc_from_input true
    remove_routing_blockages [get_routing_blockages VB*]
}

# AP.S.1: these RV vias sit in the bump corner, outside the octagon, and connect to nothing
set stray_rv {}
for {set k 0} {$k < 7} {incr k} {
    set y [expr {1654-240*$k}]
    foreach x {1281 1361} {
        append_to_collection stray_rv [get_vias -filter via_def_name==VIA11AP \
            -intersect [list [list $x $y] [list [expr {$x+1}] [expr {$y+1}]]]]
    }
}
remove_vias $stray_rv

# AP.S.1 and G.2: notch between the VDDPST wire and the slope of bump 13_2
create_shape -shape_type rect -layer AP -net VDDPST -shape_use stripe -boundary {{309 1681.104} {361.104 1723.104}}
save_step drc1

# via enclosure: 91 -> 12 -> 6
run_signoff_check icv/chk1
run_signoff_fix icv/chk1 icv/fix1 2
save_step drc2
run_signoff_check icv/chk2
set_app_options -name signoff.fix_drc.target_clock_nets -value true
run_signoff_fix icv/chk2 icv/fix2 4
save_step drc3
run_signoff_check icv/chk3

# the last ones have the VIA6 cut right at the edge of a wide M7 piece
move_via6 {1215.204 507.196 523.284 799.516 380.084 804.556 976.884 974.396 683.604 1051.676 425.044 1369.996} 0.04
save_step drc4
run_signoff_check icv/chk4
# two of them only slid along M6, so block a longer stretch
move_via6 {525.204 799.516 379.924 804.556} 3
save_step drc5

# active_bias[87] slid once more, so block the whole stretch
move_via6 {527.5 799.516} 22.5
save_step drc6
run_signoff_check icv/chk6
