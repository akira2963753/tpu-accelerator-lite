set_host_options -max_cores 8
set TECH /usr/cad/ADFP/Executable_Package/Collaterals/Tech

create_lib CHIP -ref_libs {NDM/ADFP_stdIO_physical_only.ndm NDM/N16ADFP_StdCell.ndm NDM/N16ADFP_StdIO.ndm NDM/sram.ndm} \
    -technology $TECH/APR/N16ADFP_APR_ICC2/N16ADFP_APR_ICC2_11M.10a.tf

report_ref_lib
read_verilog ./CHIP.v -top CHIP
link_block

source ./CHIP.upf
# commit_upf

read_parasitic_tech -tlup $TECH/RC/N16ADFP_STARRC/N16ADFP_STARRC_worst.nxtgrd -name rcworst
read_parasitic_tech -tlup $TECH/RC/N16ADFP_STARRC/N16ADFP_STARRC_best.nxtgrd -name rcbest
report_lib -parasitic_tech [current_lib]

set_attribute [get_site_defs unit] is_default true
set_attribute [get_site_defs unit] symmetry Y
set_attribute [get_layers {M1}] track_offset 0.045
set_attribute [get_layers {M1 M3 M5 M7 M9 M11}] routing_direction vertical
set_attribute [get_layers {M2 M4 M6 M8 M10 AP}] routing_direction horizontal
report_ignored_layers

# mcmm/CHIP.sdc is the DC SDC without set_operating_conditions and the ideal clk network:
#   sed -e 9,12d -e /ideal_net/d ../02_SYN/Netlist/CHIP_syn.sdc > mcmm/CHIP.sdc
source -echo ./mcmm/CHIP.mcmm.tcl
report_mode
# the 26 signal pads still show a VDDPST voltage mismatch here; pns.tcl fixes it
report_pvt

save_block
save_block -as CHIP:design_setup.design
save_lib