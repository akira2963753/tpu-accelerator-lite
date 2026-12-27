#!/bin/sh
# Dummy fill and signoff DRC with ICV. Run from the APR folder; about 20 min each.
# Start tcsh first, the icv path is only set there.
#   sh script/10_fill_drc.sh fill CHIP.gds 1       -> icv/f1, icv/b1, CHIP_F1.gds
#   sh script/10_fill_drc.sh drc  CHIP_F1.gds 1    -> icv/d1 (DRC), icv/a1 (antenna)
set -e
TECH=/usr/cad/ADFP/Executable_Package/Collaterals/Tech

# run_icv <run_dir> <gds> <runset> [options]
run_icv() {
    mkdir -p icv/$1
    (cd icv/$1 && icv -i ../../$2 -f GDSII -c CHIP -host_init 12 $4 $TECH/$3 > run.log 2>&1)
}

case $1 in
fill)
    run_icv f$3 $2 DUMMY/N16ADFP_Dummy_ICV/FEOL/Dummy_FEOL_ICV_16nm_ADFP_FFP.10a.encrypt &
    run_icv b$3 $2 DUMMY/N16ADFP_Dummy_ICV/BEOL/Dummy_BEOL_ICV_16nm_ADFP_FFP.10a.encrypt &
    wait
    python3 script/fix_feol.py icv/f$3/FX.gds icv/f$3/FEOL.gds      # expect 3 arrays
    python3 script/merge_fill.py CHIP_F$3.gds $2 icv/f$3/FX.gds icv/b$3/BEOL.gds
    ls -l CHIP_F$3.gds
    ;;
drc)
    run_icv d$3 $2 DRC/N16ADFP_DRC_ICV/LOGIC_TopMr_DRC/N16ADFP_DRC_ICV_11M.11_1a.encrypt -vue &
    run_icv a$3 $2 DRC/N16ADFP_DRC_ICV/ANTENNA_DRC/N16ADFP_DRC_ICV_11M_ANT.11_1a.encrypt -vue &
    wait
    tail -n 5 icv/d$3/CHIP.RESULTS icv/a$3/CHIP.RESULTS
    ;;
esac
