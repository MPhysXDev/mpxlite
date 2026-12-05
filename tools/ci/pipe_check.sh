#!/usr/bin/env bash
# Copyright (c) 2026 MPhysX
# SPDX-License-Identifier: MIT
#
# Static check of the shell code of the repository (every *.sh git tracks,
# with the scripts install.sh writes, and the run blocks of .github/): no
# command that can stop reading before the end of its input (grep -q, grep -m,
# grep -l, head, sed with q, awk with exit, read of one line) reads a pipe.
# Under pipefail the writer of such a pipe dies of SIGPIPE when it writes after
# the reader stopped, and the pipeline fails or succeeds by timing. The output
# is captured first and the reader reads the captured text (<<<).
#
# Usage: tools/ci/pipe_check.sh [FILE...]   (default: the files above)
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

cd "$REPO"
if [ $# -gt 0 ]; then
    files=("$@")
else
    mapfile -t files < <(git ls-files '*.sh' '.github/*.yml')
fi
# Lines are joined across a trailing backslash or a trailing |; comments
# (a # at the start of a line or after a blank) are dropped first.
found="$(awk '
    function flush() {
        if (cmd != "" && cmd ~ PAT) printf "%s:%d: %s\n", FILENAME, start, cmd
        cmd = ""
    }
    BEGIN {
        R = "[|][ \t]*"
        PAT = "(^|[^|])" R "(grep[ \t][^|;]*(-[a-zA-Z]*[qml]|--quiet|--max-count)" \
              "|head([ \t]|$)" \
              "|sed[ \t][^|;]*(q[ \t]*[;\x27}]|q$|[0-9]q)" \
              "|awk[ \t][^|]*exit" \
              "|read([ \t]|$))"
    }
    FNR == 1 { flush() }
    {
        line = $0
        sub(/(^|[ \t])#.*$/, "", line)
        if (cmd == "") start = FNR
        cmd = cmd " " line
        if (line ~ /\\[ \t]*$/) { sub(/\\[ \t]*$/, "", cmd); next }
        if (line ~ /[^|][|][ \t]*$/) next
        flush()
    }
    END { flush() }
' "${files[@]}")"
[ -z "$found" ] || die "a reader that can stop early reads a pipe (capture the output first, then <<<):"$'\n'"$found"
echo "pipe check: ${#files[@]} files"
