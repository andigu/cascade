#!/bin/bash
# vivado.sbatch: run Vivado batch scripts in one Slurm job with a floating license.
#
#   sbatch scripts/slurm/vivado.sbatch src/cascade/fpga/synth/common/synth.tcl
#   sbatch -c 24 --mem=360G scripts/slurm/vivado.sbatch tasks.txt
#
# Submit from the repository root; logs/ must exist there. Set the partition and account
# below or pass -p and -A to sbatch. Scripts read options from environment variables that
# sbatch passes to the job. See common.tcl for CASCADE_FPGA_WORK.
#
# An argument ending in .tcl runs that script once. Vivado writes to the Slurm log
# (default logs/vivado-<job>.out in the submit directory; pass -o to change it). Any other
# argument is a task file. Each line is one Vivado run:
#
#   NAME|VAR=value VAR=value ...|path/to/script.tcl
#
# Task-file runs start at once, split cores evenly and share one license tunnel. Each run
# writes CASCADE_LOGS/vivado-<job>-<NAME>.out. The job ends when every run finishes; it
# fails if any run fails. A job with an existing allocation runs a task file with
# `bash scripts/slurm/vivado.sbatch tasks.txt`.
#
# Vivado uses one thread per core in its run, up to its limit of 32.
# The synth.maxThreads limit caps synthesis workers separately at 8.
# Each Vivado process holds one license seat.
#
# Export site settings before sbatch. The job uses CASCADE_REPO as the repository,
# or the directory where sbatch runs (SLURM_SUBMIT_DIR):
#   CASCADE_VIVADO_SETTINGS  settings64.sh in the Vivado install
#   XILINXD_LICENSE_FILE     license server as port@host
#   CASCADE_LIC_TUNNEL_HOST  optional user@host; the job forwards license ports
#                            (CASCADE_LIC_TUNNEL_PORTS, default "2100 2101") through ssh
#                            to that host with key CASCADE_LIC_TUNNEL_KEY
#   CASCADE_FPGA_WORK_ROOT   CASCADE_FPGA_WORK defaults to CASCADE_FPGA_WORK_ROOT/flow
#   CASCADE_LOGS             logs for task-file runs (default <repo>/logs)
#SBATCH -J vivado
#SBATCH -p PARTITION
#SBATCH -A ACCOUNT
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o logs/vivado-%j.out
set -euo pipefail

REPO=${CASCADE_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
export CASCADE_REPO=$REPO

if [[ $# -ne 1 || ! -f $1 ]]; then
  echo "usage: sbatch vivado.sbatch <script.tcl | task file>" >&2
  exit 1
fi
single=0
if [[ $1 == *.tcl ]]; then
  single=1
  tasks=("||$(realpath "$1")")
else
  mapfile -t tasks < <(grep -v '^\s*\(#\|$\)' "$1")
fi
n=${#tasks[@]}
(( n > 0 )) || { echo "no tasks in $1" >&2; exit 1; }

# The license server is the only license source; ignore stale files in ~/.Xilinx.
unset LM_LICENSE_FILE
: "${XILINXD_LICENSE_FILE:?set XILINXD_LICENSE_FILE}"
export XILINXD_LICENSE_FILE
stop_tunnel() { :; }
if [[ -n ${CASCADE_LIC_TUNNEL_HOST:-} ]]; then
  # Each job opens its own SSH tunnel on a loopback address derived from the
  # job ID, so jobs on one node never share a tunnel.
  read -r -a ports <<< "${CASCADE_LIC_TUNNEL_PORTS:-2100 2101}"
  lh=127.0.$(( (SLURM_JOB_ID / 256) % 256 )).$(( SLURM_JOB_ID % 256 ))
  forwards=()
  for port in "${ports[@]}"; do forwards+=(-L "$lh:$port:localhost:$port"); done
  tunnel_up() {
    ssh -i "${CASCADE_LIC_TUNNEL_KEY:?set CASCADE_LIC_TUNNEL_KEY}" -fN -o BatchMode=yes \
        -o ExitOnForwardFailure=yes -o ServerAliveInterval=5 -o ServerAliveCountMax=3 \
        "${forwards[@]}" "$CASCADE_LIC_TUNNEL_HOST"
  }
  tunnel_up
  # A keeper restarts the tunnel within 15 s of its exit. ssh exits after 15 s
  # without an answer from the server.
  ( while sleep 15; do
      pgrep -u "$USER" -f "$lh:${ports[0]}:localhost:${ports[0]}" >/dev/null || tunnel_up 2>/dev/null || true
    done ) &
  keeper_pid=$!
  stop_tunnel() {
    kill "$keeper_pid" 2>/dev/null || true
    pkill -u "$USER" -f "$lh:${ports[0]}:localhost:${ports[0]}" 2>/dev/null || true
  }
  export XILINXD_LICENSE_FILE="${ports[0]}@$lh"
fi
launchers=()
cleanup() {
  stop_tunnel
  rm -f "${launchers[@]}"
}
trap cleanup EXIT

source "${CASCADE_VIVADO_SETTINGS:?set CASCADE_VIVADO_SETTINGS}"

threads=$(( ${SLURM_CPUS_PER_TASK:-$(nproc)} / n ))
(( threads >= 1 )) || threads=1
(( threads <= 32 )) || threads=32

# run_task NAME VARS LAUNCHER: one Vivado run with the task's variables, then the defaults.
run_task() {
  local name=$1 vars=$2 launcher=$3
  (
    for kv in $vars; do export "$kv"; done
    # Checkpoints and reports go to scratch, not to the repo.
    export CASCADE_FPGA_WORK=${CASCADE_FPGA_WORK:-${CASCADE_FPGA_WORK_ROOT:?set CASCADE_FPGA_WORK_ROOT}/flow}
    mkdir -p "$CASCADE_FPGA_WORK"
    cd "$CASCADE_REPO"
    if (( ! single )); then echo "==== task $name: $vars $tcl ===="; fi
    vivado -mode batch -nojournal -notrace -source "$launcher"
  )
}

pids=()
names=()
for task in "${tasks[@]}"; do
  IFS='|' read -r name vars tcl <<< "$task"
  launcher=$(mktemp --suffix=.tcl)
  launchers+=("$launcher")
  cat > "$launcher" <<EOF
set_param general.maxThreads $threads
if {[catch {set_param synth.maxThreads $(( threads < 8 ? threads : 8 ))} msg]} {
  puts "WARNING: synth.maxThreads not changed: \$msg"
}
puts "==== threads: general=[get_param general.maxThreads] synth=[get_param synth.maxThreads] ===="
source [file normalize {$tcl}]
EOF
  if (( single )); then
    # A single script: Vivado writes to the job's log.
    run_task "" "" "$launcher"
    exit
  fi
  logs=${CASCADE_LOGS:-$REPO/logs}
  mkdir -p "$logs"
  run_task "$name" "$vars" "$launcher" >> "$logs/vivado-$SLURM_JOB_ID-$name.out" 2>&1 &
  pids+=($!)
  names+=("$name")
done

status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "==== task ${names[$i]}: done ===="
  else
    echo "==== task ${names[$i]}: FAILED ($?) ===="
    status=1
  fi
done
exit $status
