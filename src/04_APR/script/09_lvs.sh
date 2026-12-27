#!/bin/sh
# ICV LVS, stdcell / IO / SRAM compared as black boxes (the ADFP GDS and SPICE have pins but no transistors).
# Run from the APR folder after 08: sh script/09_lvs.sh CHIP_F1.gds
GDS=$1
COLLATERALS=/usr/cad/ADFP/Executable_Package/Collaterals
LVS=$COLLATERALS/Tech/LVS/N16ADFP_LVS_ICV
IP=$COLLATERALS/IP

# run_lvs <run_dir> [extra icv options]; the runset looks for unit.cdl and DFM/ in the run directory
run_lvs() {
    dir=$1
    shift
    ln -sfn $LVS/unit.cdl $dir/unit.cdl
    ln -sfn $LVS/MAIN_DECK/DFM $dir/DFM
    (cd $dir && icv -i ../../$GDS -f GDSII -c CHIP -s CHIP.nt -sf ICV -stc CHIP \
        -host_init 12 "$@" -vue $LVS/MAIN_DECK/N16ADFP_LVS_ICV > run.log 2>&1)
}
mkdir -p icv/lvs icv/lvs3 icv/lvs4

# 1. Verilog + SPICE -> ICV netlist.
#    -verilog-b1 VDD merges every supply1 net into VDD, so VDDPST must not stay declared as supply1.
sed '/^supply1 VDDPST/d' CHIP_pr_lvs.v > icv/lvs3/l.v
(cd icv/lvs3 && icv_nettran \
    -sp $IP/stdcell/*/SPICE/* $IP/stdio/*/SPICE/* $IP/sram/*/SPICE/* $LVS/source.added \
    -verilog l.v -verilog-b1 VDD -verilog-b0 VSS \
    -cell CHIP -undefFile un.t -outType ICV -outName CHIP.nt > nt.log 2>&1)
grep -c VDDPST=VDDPST icv/lvs3/CHIP.nt   # one per IO pad: 36

# 2. First pass without black boxes. It fails on purpose; its report supplies the cell list.
cp icv/lvs3/CHIP.nt icv/lvs/CHIP.nt
run_lvs icv/lvs
{
    echo 'lvs_black_box_options('
    echo 'equiv_cells = {'
    sed -n 's/^.*GEN\[\(.*\), .*$/{"\1", "\1"},/p' icv/lvs/CHIP.LVS_ERRORS | sort -u | sed '$s/,$//'
    echo '});'
} > icv/lvs3/bb.rs
wc -l icv/lvs3/bb.rs   # about 700 cells; an empty list only gives a warning in run.log

# 3. Real comparison, nothing hidden. VPP / VBB / PUDELAY stay reported as black box port errors.
run_lvs icv/lvs3 -e bb.rs

# 4. Same comparison without those three pins, to show that nothing else is wrong.
cp icv/lvs3/bb.rs icv/lvs4/bb.rs
sed -r -e 's/[^ ]*=(VPP|VBB|PUDELAY)\b//g' -e 's/\b(VPP|VBB|PUDELAY)\b//g' icv/lvs3/CHIP.nt > icv/lvs4/CHIP.nt
run_lvs icv/lvs4 -e bb.rs

grep -A 16 'Error summary' icv/lvs3/CHIP.LVS_ERRORS
grep 'Final comparison' icv/lvs4/CHIP.LVS_ERRORS
