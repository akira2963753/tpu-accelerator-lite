# ICV DRC inside ICC2, for the via enclosure errors that the router does not see (91 last time).
# usage: check_signoff icv/chk1; fix_signoff icv/chk1 icv/fix1 2
set COLLATERALS /usr/cad/ADFP/Executable_Package/Collaterals
set_app_options -name signoff.check_drc.runset -value $COLLATERALS/Tech/DRC/N16ADFP_DRC_ICV/LOGIC_TopMr_DRC/N16ADFP_DRC_ICV_11M.11_1a.encrypt
# not stream_out_map: ICV cannot read the CUSTOM_CB line that 07 adds (GDS-017)
set_app_options -name signoff.physical.layer_map_file -value $COLLATERALS/Tech/APR/N16ADFP_APR_ICC2/N16ADFP_APR_ICC2_Gdsout_11M.10a.map
set_app_options -name signoff.physical.merge_stream_files -value [list \
    $COLLATERALS/IP/stdcell/N16ADFP_StdCell/GDS/N16ADFP_StdCell.gds \
    $COLLATERALS/IP/stdio/N16ADFP_StdIO/GDS/N16ADFP_StdIO.gds \
    $COLLATERALS/IP/bondpad/N16ADFP_BondPad/GDS/N16ADFP_BondPad.gds \
    $COLLATERALS/IP/sram/N16ADFP_SRAM/GDS/N16ADFP_SRAM_100a.gds \
]
set_app_options -name signoff.fix_drc.target_clock_nets -value true

proc check_signoff {run_dir} {
    save_block                          ;# ICV reads the block on disk, not the one in memory
    set_app_options -name signoff.check_drc.run_dir -value $run_dir
    signoff_check_drc -select_rules {M*.EN.* VIA*.EN.* AP.* G.2* CB2*}
}
proc fix_signoff {check_dir run_dir loops} {
    set_app_options -name signoff.fix_drc.init_drc_error_db -value $check_dir
    set_app_options -name signoff.fix_drc.run_dir -value $run_dir
    signoff_fix_drc -max_number_repair_loop $loops -select_rules {M7.EN.31.* VIA3.EN.31.* VIA5.EN.31.*}
}

# For what is left: block VIA6 at the error, repair locally, unblock. A larger half_width
# keeps the via from sliding along M6 to the next bad spot.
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

# list what the last check_signoff found
proc show_signoff {} {
    set data [open_drc_error_data -name signoff_check_drc.err]
    foreach_in_collection e [get_drc_errors -error_data $data *] {
        puts "[get_attribute $e type_name] [get_attribute $e bbox]"
    }
}

# 04_APRv2: 86 errors -> fix_signoff -> 8 -> move_via6 -> 0
#   check_signoff icv/chk1; fix_signoff icv/chk1 icv/fix1 2; check_signoff icv/chk2; show_signoff
#   move_via6 {714.804 789.436 500.724 819.676 1344.164 1041.436 414.484 715.676 1035.604 744.876 \
#       1043.044 924.396 936.644 1127.436 1178.164 1143.196} 3
#   check_signoff icv/chk3
