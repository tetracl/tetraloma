# shellcheck shell=bash disable=SC2154
# Sourced by remote-dev.sh after validating the CPU command. Only private,
# checked storage is used for the staged script, command output and status.
rex_ssh() {
    # shellcheck disable=SC2086,SC2029 # generated commands and validated paths
    ssh $DEV_SSH_OPTS "$DEV_HOST" "$@"
}

# Runs inside Rex. The lock belongs to this process, including while the
# local runner performs rsync. A lost reader has no control over its lifetime.
rex_worker() {
    set -eu
    cd "$1"
    umask 077
    trap 'echo "$?" >status.tmp && mv status.tmp status' EXIT
    echo $$ >pid.tmp
    mv pid.tmp pid
    exec 9>../dev.lock
    flock 9
    echo "Locked. Waiting for sync."
    touch ready
    SECONDS=0
    until [[ -e start ]]; do
        if (( SECONDS >= 1800 )); then
            # Do not release the development lock under an active rsync.
            exec 8>sync.lock
            flock 8
            if [[ -e start ]]; then exec 8>&-; break; fi
            rm -f ready
            echo "Sync timed out" | tee stderr >&2
            exit 125
        fi
        sleep 0.2
    done
    mkfifo out.pipe err.pipe
    tee stdout <out.pipe 9>&- &
    out=$!
    tee stderr <err.pipe >&2 9>&- &
    err=$!
    rc=0
    bash command >out.pipe 2>err.pipe 9>&- || rc=$?
    wait "$out"
    wait "$err"
    echo "Command exited $rc"
    exit "$rc"
}

# shellcheck disable=SC2016 # literal script for the remote shell
rex_stage() {
    emit_remote_env_preamble
    cat <<'EOF_STAGE'
umask 077
set -e
command -v flock >/dev/null
command -v python3 >/dev/null
mkdir -p "$DEV_BASE/.locks" "$DEV_BASE/target" "$REMOTE_TREE" "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$TMPDIR"
dir=$(mktemp -d "$DEV_BASE/.locks/rex.XXXXXXXXXX")
EOF_STAGE
    printf "cat >\"\$dir/worker\" <<'END_WORKER'\n"
    declare -f rex_worker
    echo 'rex_worker "$1"'
    echo END_WORKER
    printf "base64 -d >\"\$dir/command\" <<'END_COMMAND'\n"
    build_exec_script "$@" | base64
    printf '\nEND_COMMAND\necho "$dir"\n'
}

rex_dev_cleanup() {
    if [[ -n ${REX_READER:-} ]]; then
        kill "$REX_READER" 2>/dev/null || :
        wait "$REX_READER" 2>/dev/null || :
    fi
    if [[ -s $REX_DONE ]]; then REX_DETACHED=0; fi
    rm -f "$REX_DONE"
    # shellcheck disable=SC2153 # REX_PANE comes from rex_open
    if [[ -z $REX_PANE ]]; then
        dev_msg "Launch uncertain. Check Rex and $REX_DIR before retrying."
        return
    fi
    if [[ ${REX_DETACHED:-0} == 1 ]]; then
        echo "Retaining $REX_SESSION ($REX_PANE). Check rex -S $DEV_HOST capture -s $REX_SESSION -b $REX_PANE --trim and $REX_DIR before retrying." >&2
        return
    fi
    rex_close || return
    rex_ssh bash -s -- "$REX_DIR" <<'CLEAN' || dev_msg "could not clear $REX_DIR"
cd "$1" || exit 1
while [[ -f pid && ! -f status ]] && kill -0 "$(<pid)" 2>/dev/null; do
    (( SECONDS < 5 )) || exit 1
    sleep 0.1
done
rm -f worker command status status.tmp pid pid.tmp ready sync.lock start stdout stderr out.pipe err.pipe
rmdir "$1"
CLEAN
}

rex_dev_run() {
    # shellcheck disable=SC2034 # consumed by build_exec_script
    RUN_ID="rex-$$-$(date +%s)"
    REX_DIR=$(rex_stage "$@" | rex_ssh bash -s) || dev_die 125 "cannot stage Rex job"
    if ! [[ $REX_DIR == "$DEV_BASE/.locks/"* && ${REX_DIR##*/} =~ ^rex\.[[:alnum:]]{10}$ && $REX_DIR == "$DEV_BASE/.locks/${REX_DIR##*/}" ]]; then
        dev_die 125 "invalid staging path"
    fi
    REX_DONE=$(mktemp) || exit 125
    REX_DETACHED=0
    REX_READER=""
    trap rex_dev_cleanup EXIT
    trap 'REX_DETACHED=0; exit 130' INT
    trap 'REX_DETACHED=0; exit 143' TERM
    trap 'exit 129' HUP
    rex_open "CPU ${REX_DIR##*/}" bash "$REX_DIR/worker" "$REX_DIR" || exit 125
    rex_ssh bash -s -- "$REX_DIR" <<'WAIT' || dev_die 125 "Rex lock unavailable"
cd "$1" || exit 1
until [[ -f ready ]]; do
    [[ ! -f status && $SECONDS -lt 1800 ]] || exit 1
    if [[ -f pid ]]; then kill -0 "$(<pid)" || exit 1; fi
    sleep 0.2
done
WAIT
    if [[ $OPT_NO_SYNC == 0 ]]; then
        # Wait out any expiry check, then prove this worker still owns the sync.
        (dev_sync "--rsync-path=exec 8>$REX_DIR/sync.lock && flock 8 && test -f $REX_DIR/ready && exec rsync") ||
            dev_die 125 "Rex sync failed"
    fi
    # After this point a lost connection may mean the job is already running.
    # The reader can touch the same start marker again, never launch again.
    REX_DETACHED=1
    local rc=0
    python3 "$DEV_DIR/rex-follow.py" "$DEV_HOST" "$DEV_SSH_OPTS" "$REX_DIR" "$REX_DONE" &
    REX_READER=$!
    wait "$REX_READER" || rc=$?
    REX_READER=""
    [[ -s $REX_DONE ]] || exit 125
    exit "$rc"
}
