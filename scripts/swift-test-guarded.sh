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
# Memory is the PHYSICAL FOOTPRINT (`footprint -p <pid>`, the figure Activity Monitor shows), not RSS.
# MLX/Metal buffers live outside RSS (measured: a Kandinsky test with 53 GB footprint had 46 MB RSS),
# so RSS-based guards are blind to GPU tests. Footprint includes IOAccelerator (GPU) memory on Apple Silicon.
#
# Usage: scripts/swift-test-guarded.sh [swift test args…]   (run from the package directory)
# Env:   TEST_TIMEOUT_S (default 600), TEST_MEM_LIMIT_GB (default 8, summed physical footprint of the tree).
# Output: the peak summed footprint is printed at the end of every run, under the limit or not.
set -u
timeout_s="${TEST_TIMEOUT_S:-600}"
limit_gb="${TEST_MEM_LIMIT_GB:-8}"
limit_mb=$(( limit_gb * 1024 ))

swift test "$@" &
root=$!
seen=" $root "
peak_mb=0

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

# Physical footprint of one pid in MB (0 if it is gone). `footprint -p` prints e.g. "Footprint: 5296 KB".
footprint_mb() {
    footprint -p "$1" 2>/dev/null | awk '
        /Footprint:/ {
            for (i = 1; i <= NF; i++) if ($i == "Footprint:") { v = $(i+1); u = $(i+2) }
            if (u == "KB") mb = v / 1024
            else if (u == "GB") mb = v * 1024
            else if (u == "MB") mb = v
            else mb = v / 1048576
            printf "%d\n", mb
        }'
}

# Summed physical footprint (MB) of every live pid in the tree.
tree_footprint_mb() {
    local p total=0 mb
    for p in $(alive); do
        mb=$(footprint_mb "$p")
        total=$(( total + ${mb:-0} ))
    done
    echo "$total"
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
    mb=$(tree_footprint_mb)
    (( mb > peak_mb )) && peak_mb=$mb
    if (( mb > limit_mb )); then
        kill_all "physical footprint ${mb} MB over the ${limit_gb} GB ceiling (peak ${peak_mb} MB)"
        wait "$root" 2>/dev/null
        echo "swift-test-guarded: peak physical footprint ${peak_mb} MB (limit ${limit_gb} GB)" >&2
        exit 137
    fi
    if (( SECONDS - start > timeout_s )); then
        kill_all "timeout after ${timeout_s}s"
        wait "$root" 2>/dev/null
        echo "swift-test-guarded: peak physical footprint ${peak_mb} MB (limit ${limit_gb} GB)" >&2
        exit 124
    fi
    sleep 2
done
wait "$root"; status=$?
# A helper that outlived a normal exit (crash of swift test, hang after the report) is an orphan too.
kill_all "survivors after exit"
echo "swift-test-guarded: peak physical footprint ${peak_mb} MB (limit ${limit_gb} GB)" >&2
exit $status
