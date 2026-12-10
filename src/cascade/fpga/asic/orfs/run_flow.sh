#!/bin/bash
# run_flow.sh <period_ps> <run name> [make targets]: one ORFS run of the layer.
#
# The run directory is $CASCADE_ASIC_WORK/runs/<run name>. CASCADE_ASIC_TREE is
# the port.sh output, CASCADE_ASIC_DIR the fpga/asic directory,
# CASCADE_ASIC_LAYER the trunk layer (default 8), CASCADE_ASIC_CONFIG the design
# config in orfs/ (default config.mk), and NUM_CORES the threads. The make
# targets default to the full flow (synth through final reports).
# CASCADE_FLOW_LOG sets the log file (default <run>/flow.log). CASCADE_ASIC_WORK
# is required. CASCADE_IMG is the ORFS image (default
# $CASCADE_ASIC_WORK/img/orfs.sif). CASCADE_ASIC_BINDS lists the host
# directories that the image sees, comma separated (default $CASCADE_ASIC_WORK).
set -euo pipefail
period=$1; name=$2; shift 2
targets=${*:-}
CASCADE_ASIC_WORK=${CASCADE_ASIC_WORK:?set CASCADE_ASIC_WORK}
CASCADE_ASIC_TREE=${CASCADE_ASIC_TREE:-$CASCADE_ASIC_WORK/d19/tree}
CASCADE_ASIC_DIR=${CASCADE_ASIC_DIR:-$CASCADE_ASIC_WORK/d19/asic}
CASCADE_ASIC_LAYER=${CASCADE_ASIC_LAYER:-8}
img=${CASCADE_IMG:-$CASCADE_ASIC_WORK/img/orfs.sif}
run=$CASCADE_ASIC_WORK/runs/$name
mkdir -p "$run"
echo "run $name: period $period ps, layer $CASCADE_ASIC_LAYER, targets '${targets:-all}', start $(date)"
singularity exec -B "${CASCADE_ASIC_BINDS:-$CASCADE_ASIC_WORK}" "$img" bash -c "
  source /OpenROAD-flow-scripts/env.sh >/dev/null
  make -C /OpenROAD-flow-scripts/flow \
    DESIGN_CONFIG=$CASCADE_ASIC_DIR/orfs/${CASCADE_ASIC_CONFIG:-config.mk} WORK_HOME=$run \
    CASCADE_ASIC_TREE=$CASCADE_ASIC_TREE CASCADE_ASIC_DIR=$CASCADE_ASIC_DIR CASCADE_ASIC_LAYER=$CASCADE_ASIC_LAYER \
    CASCADE_ASIC_TOP=${CASCADE_ASIC_TOP:-asic_layer} CASCADE_ASIC_DW_C0=${CASCADE_ASIC_DW_C0:-0} \
    CASCADE_CLOCK_PERIOD_PS=$period NUM_CORES=${NUM_CORES:-8} $targets
" > "${CASCADE_FLOW_LOG:-$run/flow.log}" 2>&1 && status=0 || status=$?
echo "run $name: exit $status, end $(date)"
