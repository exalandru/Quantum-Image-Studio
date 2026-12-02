#!/bin/bash
# Runs `swift test` with a wall-clock limit and a memory ceiling, and on either limit (or on exit)
# kills `swift test` and EVERY process it spawned, `swiftpm-testing-helper` included.
#
# Why: `timeout N swift test` (or `swift test &`) only signals the `swift test` process. Its test
# helper is re-parented to launchd and keeps running; a test stuck in an allocating loop then grows
# without bound. Four such orphans reached 88–271 GB and froze the machine (WindowServer watchdog).
#
# The helper runs in its OWN process group (measured: helper pgid != swift test pgid), so a group
# kill misses it. The guard therefore tracks the descendant tree by parent pid, every second, and
# remembers every pid it has seen: once `swift test` dies the helper is re-parented to launchd and
# can no longer be found by its parent.
#
# Usage: scripts/swift-test-guarded.sh [swift test args…]
# Env:   TEST_TIMEOUT_S (default 600), TEST_MEM_LIMIT_GB (default 8, summed over the whole tree).
set -u
timeout_s="${TEST_TIMEOUT_S:-600}"
limit_kb=$(( ${TEST_MEM_LIMIT_GB:-8} * 1024 * 1024 ))

swift test "$@" &
root=$!
seen=" $root "

# Adds every live descendant of $root (and of every pid already seen) to $seen.
track() {
    local table changed=1
    table=$(ps -A -o pid=,ppid=)
    while (( changed )); do
        changed=0
        while read -r pid ppid; do
            if [[ "$seen" == *" $ppid "* && "$seen" != *" $pid "* ]]; then
                seen+="$pid "; changed=1
            fi
        done <<< "$table"
    done
}

alive() {
    local p out=""
    for p in $seen; do kill -0 "$p" 2>/dev/null && out+="$p "; done
    echo "$out"
}

kill_all() {
    local live
    track
    live=$(alive)
    [[ -z "$live" ]] && return
    [[ -n "${1:-}" ]] && echo "swift-test-guarded: $1 — killing $live" >&2
    kill -TERM $live 2>/dev/null
    sleep 2
    live=$(alive)
    [[ -n "$live" ]] && kill -KILL $live 2>/dev/null
}
trap 'kill_all "interrupted"; exit 130' INT TERM

start=$SECONDS
while kill -0 "$root" 2>/dev/null; do
    track
    rss_kb=$(ps -o rss= -p "$(alive | tr ' ' ',' | sed 's/,$//')" 2>/dev/null | awk '{ s += $1 } END { print s + 0 }')
    if (( rss_kb > limit_kb )); then
        kill_all "memory $(( rss_kb / 1024 )) MB over the ${TEST_MEM_LIMIT_GB:-8} GB ceiling"
        wait "$root" 2>/dev/null; exit 137
    fi
    if (( SECONDS - start > timeout_s )); then
        kill_all "timeout after ${timeout_s}s"
        wait "$root" 2>/dev/null; exit 124
    fi
    sleep 1
done
wait "$root"; status=$?
# A helper that outlived a normal exit (crash of swift test, hang after the report) is an orphan too.
kill_all "survivors after exit"
exit $status
