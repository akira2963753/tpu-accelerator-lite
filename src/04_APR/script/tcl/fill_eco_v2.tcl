# Timing ECO after the metal fill in 04_APRv2, starting from drc1. A record: names are specific to this run.
# With the first fill (icv/b1) read back: setup -30 ps / 152, hold -1.9 ps / 8,
# 43 max_transition and 36 max_capacitance.
source ./script/tcl/eco.tcl
set U u_TOP_u_TPU_u_UB_Wrapper

# round 1: the swaps alone bring setup to 2 violations
for {set i 0} {$i < 5} {incr i} {swap_slowest 0.003}
fix_hold 0.002
fix_slow_nets                           ;# 57 nets
add_repeaters $U/ctmTdsLR_1_98089/ZN {421.5 443}
remove_fill_cells [get_fill_cells]
remove_cells [get_cells -filter ref_name=~FILL*BWP16P90*]
legalize_and_route
# -> without fill: setup -10.5 ps / 4, hold -12.9 ps / 2, DRC 0, antenna 0

# round 2: leave some margin for the next fill
set eco {}
swap_slowest 0.012
swap_slowest 0.008
swap_slowest 0.008
fix_hold 0.0035
legalize_and_route
# -> without fill: setup clean, hold about 0 / 1. With the first fill: setup -3.9 ps / 3, hold clean,
# 4 max_transition; max_capacitance is left on 21 tie cell nets only.

# round 3
for {set i 0} {$i < 4} {incr i} {swap_slowest 0.004}
set eco {}
fix_hold 0.0006
# fix_slow_nets had put this one on a clock net (it skipped clocks by name; now it checks net_type)
remove_buffers [get_cells $U/eco_cell_1089_0]
add_repeaters $U/ctmTdsLR_1_74482/ZN {795 1533}
add_repeaters $U/eco_cell_1023_0/Z {1030 560}
add_repeaters u_TOP_u_TPU_u_RSA/eco_cell_1035_0/Z {1030 920}
resize $U/eco_cell_1067_0 BUFFD12BWP16P90LVT
remove_fill_cells [get_fill_cells]
legalize_and_route
# -> setup clean, hold -0.6 ps / 1, DRC 0, three antenna errors on the 275 and 330 um pieces in front
# of the new buffers

# round 4
set eco {}
fix_hold 0.001
add_repeaters $U/eco_cell_1023_0/Z {1012 680}
add_repeaters u_TOP_u_TPU_u_RSA/eco_cell_1035_0/Z {944 1000}
legalize_and_route
# -> setup and hold clean, two antenna errors left at (1030.2, 920.7)
route_detail -incremental true          ;# -> antenna 0, DRC 0; saved as eco

# signoff DRC in ICC2 (check_signoff icv/chk4): 0
# create_fillers.tcl, connect_pg_net, set_vddpst, remove_stdcell_fillers_with_violation: all checks 0
# saved as dfm2, CHIP2.gds, 10_fill_drc.sh fill CHIP2.gds 2, read_fill.tcl with icv/b2/BEOL.gds
# -> with the second fill: setup -3.8 ps / 2, hold clean

# round 5: 20 nm -> 16 nm channel with the same VT. Same pins and same implant, so routing, fillers
# and metal fill all stay as they are.
foreach c {U2130 copt_gre_mt_inst_113634 HFSINV_673_13464 HFSINV_985_13465} {
    set ref [get_attribute [get_cells $U/$c] ref_name]
    size_cell $U/$c $LIB_STD/[string map {20P90 16P90} $ref]
}
# -> with the second fill: setup clean (+2.8 ps), hold clean (+0.6 ps), DRC 0, antenna 0
# saved as fill2 and 08_outputfile.tcl; remove_fill_cells [get_fill_cells], CHIP3.gds, fill 3 = CHIP_F3.gds.
# icv/b3/BEOL.gds read back: setup +2.8 ps, hold +0.6 ps, saved as fill3 (final)
