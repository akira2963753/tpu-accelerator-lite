# Continues from the open block. usage: set GDS CHIP.gds; source ./script/07_streamout.tcl
set COLLATERALS /usr/cad/ADFP/Executable_Package/Collaterals

# first time only: die outline on 108;250, and a project copy of the layer map with that layer
if {[sizeof_collection [get_layers -quiet CUSTOM_CB]] == 0} {
    source ./script/tcl/create_chip_boundary_icc2.tcl
}
if {![file exists stream_out_map]} {
    file copy $COLLATERALS/Tech/APR/N16ADFP_APR_ICC2/N16ADFP_APR_ICC2_Gdsout_11M.10a.map stream_out_map
    file attributes stream_out_map -permissions u+w
    set outfile [open stream_out_map a]
    # layer:purpose, otherwise write_gds reads CUSTOM as the GDS layer number (GDS-040)
    puts $outfile "\nCUSTOM_CB:CUSTOM 108 250"
    close $outfile
}

write_gds -merge_files [list \
    $COLLATERALS/IP/stdcell/N16ADFP_StdCell/GDS/N16ADFP_StdCell.gds \
    $COLLATERALS/IP/stdio/N16ADFP_StdIO/GDS/N16ADFP_StdIO.gds \
    $COLLATERALS/IP/bondpad/N16ADFP_BondPad/GDS/N16ADFP_BondPad.gds \
    $COLLATERALS/IP/sram/N16ADFP_SRAM/GDS/N16ADFP_SRAM_100a.gds \
] -layer_map stream_out_map -units 1000 -long_names $GDS
