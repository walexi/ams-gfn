#!/bin/bash
# Extract with Magic and check LVS with Netgen. Called by code/realsim.py.
exec docker run --rm --network none -e PDK_ROOT="$PDK_ROOT" -v "$PDK_ROOT:$PDK_ROOT" -v "$EXP_DIR:$EXP_DIR" -v "$AL_RUNS:$AL_RUNS" -w "$EXP_DIR/inputs/flow" osi-lvs bash 2_flow/2_reroute_lvs.sh "$1"
