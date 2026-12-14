#!/bin/bash

SP_DIR=$1

if [[ -z $SP_DIR ]]; then
    echo "Missing argument SP_DIR"
    exit 1
fi

SP_NL=$(basename $SP_DIR)
CUR_DIR=$(pwd)

echo "I received SP_DIR: $SP_DIR SP_NL: $SP_NL"

python "2_flow/1_lvs/0_sp2lvs.py" "$SP_DIR/$SP_NL.sp" "$SP_DIR/$SP_NL.lvs.spice"
cd $SP_DIR && $CUR_DIR/2_flow/1_lvs/1_pex.sh "${SP_NL^^}_0.gds" && cd $CUR_DIR
cd $SP_DIR && netgen -batch lvs "gds-extracted_lvs.spice ${SP_NL^^}_0" "$SP_NL.lvs.spice $SP_NL" $CUR_DIR/2_flow/1_lvs/2_netgen_setup.tcl && cd $CUR_DIR