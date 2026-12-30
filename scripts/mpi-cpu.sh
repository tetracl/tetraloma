# Shared by mpi-test.sh and run-examples.sh. Both run under Bash 3.2 on macOS.
# shellcheck shell=bash

# Match tetraloma-device's performance core count. The last level contains
# efficiency cores. Use one worker if sysctl is unavailable or restricted.
mpi_performance_cores() {
    local levels i count total=0
    levels=$(sysctl -n hw.nperflevels 2>/dev/null) || return 1
    [[ $levels =~ ^[0-9]+$ ]] && ((levels >= 2 && levels <= 16)) || return 1
    for ((i = 0; i < levels - 1; i++)); do
        count=$(sysctl -n "hw.perflevel$i.physicalcpu" 2>/dev/null) || return 1
        [[ $count =~ ^[0-9]+$ ]] || return 1
        total=$((total + count))
    done
    echo "$total"
}

# Recompute from the caller's original environment for each rank count.
mpi_auto_threads=
case ${TETRALOMA_TEST_DEVICE:-cpu} in
    cpu | native-cpu)
        if [[ ! ${TETRALOMA_CPU_THREADS+set} && $(uname -s) == Darwin ]]; then
            mpi_auto_threads=$(mpi_performance_cores || echo 1)
        fi
        ;;
esac

mpi_configure_threads() {
    local n=$1 threads
    if [[ -n $mpi_auto_threads ]]; then
        unset TETRALOMA_CPU_THREADS
        if ((n > 1)); then
            threads=$((mpi_auto_threads / n))
            export TETRALOMA_CPU_THREADS=$((threads > 0 ? threads : 1))
        fi
    fi
}
