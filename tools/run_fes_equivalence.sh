#!/bin/bash
# Equivalence tests: derivative Gray-code FES vs naive, n=12..20
#
# Run this INSIDE WSL. The binary is a Linux ELF and the default tree path is
# the WSL view of the checkout (/mnt/c/...); everywhere else it runs nothing.
#
# THIS GATE USED TO STATE A TOTAL IT NEVER MEASURED. It appended
# "Total systems checked: 1150" as a literal after five arms it never checked
# the exit status of, and it exited 0. Measured against the pre-fix blob
# 65c91021 with no binary present: all five arms printed
# "./build/mq/mq_fes_linux: No such file or directory", the log still closed on
# "Total systems checked: 1150", and the script returned 0. The total is now
# the sum of what the arms themselves state, and any arm that does not measure
# fails the run.
set -uo pipefail

cd "$(dirname "$0")/.." || { echo "error: cannot resolve the repository root" >&2; exit 2; }

BINARY=./build/mq/mq_fes_linux
LOG=./logs/mq/c_fes_equivalence_r2.log

if [ ! -x "$BINARY" ]; then
    echo "error: $BINARY is missing or not executable -- build it first" >&2
    echo "       (the log is left untouched: no arm ran, so it states nothing)" >&2
    exit 2
fi

ARM_N=(12 14 16 18 20)
ARM_SYSTEMS=(500 300 200 100 50)

mkdir -p "$(dirname "$LOG")"
{
    echo "=== C FES equivalence tests (derivative Gray-code vs naive) ==="
    echo "WSL gcc 15.2, -O3 -march=native"
    echo
} > "$LOG"

TOTAL=0
FAILED=0

for i in "${!ARM_N[@]}"; do
    n=${ARM_N[$i]}
    systems=${ARM_SYSTEMS[$i]}
    echo "--- n=$n, $systems systems ---" >> "$LOG"

    out=$("$BINARY" --equivalence "$n" "$systems" 2>&1)
    rc=$?
    printf '%s\n' "$out" >> "$LOG"
    echo >> "$LOG"

    if [ "$rc" -ne 0 ]; then
        echo "ARM FAILED    n=$n rc=$rc -- the binary stated no equivalence" >&2
        FAILED=$((FAILED + 1)); continue
    fi

    line=$(printf '%s\n' "$out" | grep -E "C FES equivalence at n=$n: [0-9]+ systems, [0-9]+ mismatches" | tail -1)
    if [ -z "$line" ]; then
        echo "ARM UNMEASURED n=$n -- output carries no equivalence line" >&2
        FAILED=$((FAILED + 1)); continue
    fi

    measured=${line#*: }; measured=${measured%% *}
    mismatches=${line##*, }; mismatches=${mismatches%% *}

    if [ "$measured" -ne "$systems" ]; then
        echo "ARM SHORT     n=$n -- stated $measured systems, asked for $systems" >&2
        FAILED=$((FAILED + 1)); continue
    fi
    if [ "$mismatches" -ne 0 ]; then
        echo "ARM MISMATCH  n=$n -- $mismatches of $measured systems disagree" >&2
        FAILED=$((FAILED + 1)); continue
    fi

    TOTAL=$((TOTAL + measured))
done

if [ "$FAILED" -ne 0 ]; then
    echo "Total systems checked: $TOTAL -- INCOMPLETE, $FAILED of ${#ARM_N[@]} arms did not measure" >> "$LOG"
    echo "FAILED: $FAILED of ${#ARM_N[@]} arms did not measure; $TOTAL is not a result" >&2
    exit 1
fi

echo "Total systems checked: $TOTAL" >> "$LOG"
echo "EQ_DONE"
