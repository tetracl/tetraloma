# shellcheck shell=bash
# Shared by the CPU runner and the A4000 direct-job monitor. A Rex label
# must match the corresponding SSH alias. No automatic installation or fallback.
rex_has_socket() { [[ -S $1 ]]; }

rex_configure() {
    REX_TARGET=""
    REX_PANE=""
    case " ${TETRALOMA_REX_HOSTS:-} " in
        *" $1 "*) ;;
        *) return 0 ;;
    esac
    [[ $1 =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || return 125
    REX_TARGET=$1
    if ! rex_has_socket "${SSH_AUTH_SOCK:-}" && command -v launchctl >/dev/null; then
        local socket
        socket=$(launchctl getenv SSH_AUTH_SOCK)
        if rex_has_socket "$socket"; then export SSH_AUTH_SOCK="$socket"; fi
    fi
    if ! command -v rex >/dev/null || ! command -v python3 >/dev/null; then
        echo "Rex targets require rex and python3" >&2
        return 125
    fi
}

rex_open() {
    local info ids
    info=$(rex -S "$REX_TARGET" new "$1" --window Tests --keep-open --json --shell=none -- "${@:2}") || {
        echo "Rex launch uncertain. Check rex -S $REX_TARGET ls for $1 before retrying." >&2
        return 125
    }
    ids=$(python3 -c 'import json,sys
s=json.load(sys.stdin)
print(s["session_id"],s["initial_windows"][0]["block_ids"][0])' <<<"$info") || ids=""
    read -r REX_SESSION REX_PANE <<<"$ids"
    if [[ ! $REX_SESSION =~ ^session:[a-zA-Z0-9-]+$ || ! $REX_PANE =~ ^block:[a-zA-Z0-9-]+$ ]]; then
        REX_PANE=""
        echo "Invalid Rex IDs. Check rex -S $REX_TARGET ls for $1 before retrying." >&2
        return 125
    fi
    printf 'Rex %s on %s: %s %s\n' "$1" "$REX_TARGET" "$REX_SESSION" "$REX_PANE" >&2
}

# Never remove another pane the maintainer may have added during the run.
# A last-pane close can leave an empty session, so end an owned session explicitly.
rex_close() {
    [[ -n ${REX_PANE:-} ]] || return 0
    local info mode wait
    for wait in 0 5 15; do
        sleep "$wait"
        info=$(rex -S "$REX_TARGET" session inspect "$REX_SESSION" --json) || continue
        mode=$(python3 -c 'import json,sys
s=json.load(sys.stdin)
if s["session_id"] != sys.argv[1]: sys.exit(1)
windows=s["windows"] or []
blocks=[b["block_id"] for w in windows for layer in (w["layers"] or []) for b in (layer["blocks"] or [])]
print("kill" if not windows or (len(windows)==1 and blocks==[sys.argv[2]]) else "close")' "$REX_SESSION" "$REX_PANE" <<<"$info") || break
        if [[ $mode == kill ]]; then
            rex -S "$REX_TARGET" kill "$REX_SESSION" >&2 || continue
        else
            rex -S "$REX_TARGET" block close "$REX_PANE" -s "$REX_SESSION" >&2 || continue
        fi
        REX_PANE=""
        return 0
    done
    echo "Check Rex session $REX_SESSION on $REX_TARGET and close pane $REX_PANE after collection" >&2
    return 125
}
