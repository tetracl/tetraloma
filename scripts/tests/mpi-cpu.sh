#!/usr/bin/env bash
# Check rank budgets without requiring a particular CPU or MPI installation.
set -euo pipefail
cd "$(dirname "$0")/../.."

uname() { echo "${system:-Darwin}"; }
sysctl() {
    case $2 in
        hw.nperflevels) echo "${levels:-3}" ;;
        hw.perflevel0.physicalcpu) echo 2 ;;
        hw.perflevel1.physicalcpu) echo 6 ;;
        *) return 1 ;;
    esac
}

unset TETRALOMA_CPU_THREADS
export TETRALOMA_TEST_DEVICE=native-cpu
# shellcheck source=/dev/null
source scripts/mpi-cpu.sh
# Count both performance levels, recompute per launch, and leave one rank uncapped.
mpi_configure_threads 2
[[ $TETRALOMA_CPU_THREADS == 4 ]]
mpi_configure_threads 3
[[ $TETRALOMA_CPU_THREADS == 2 ]]
mpi_configure_threads 16
[[ $TETRALOMA_CPU_THREADS == 1 ]]
mpi_configure_threads 1
[[ ! ${TETRALOMA_CPU_THREADS+set} ]]

check_budget() {
    # shellcheck source=/dev/null
    source scripts/mpi-cpu.sh
    mpi_configure_threads 4
    [[ ${TETRALOMA_CPU_THREADS-unset} == "$1" ]]
}

levels=unknown check_budget 1
unset TETRALOMA_CPU_THREADS
system=Linux check_budget unset
TETRALOMA_TEST_DEVICE=metal-native check_budget unset
# `cpu` and no name select the native backend too.
TETRALOMA_TEST_DEVICE=cpu check_budget 2
unset TETRALOMA_CPU_THREADS
TETRALOMA_TEST_DEVICE='' check_budget 2
unset TETRALOMA_CPU_THREADS
TETRALOMA_CPU_THREADS=7 check_budget 7
# Invalid explicit values must still reach the native client for validation.
TETRALOMA_CPU_THREADS='' check_budget ''
