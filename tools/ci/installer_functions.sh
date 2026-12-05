#!/usr/bin/env bash
# Copyright (c) 2026 MPhysX
# SPDX-License-Identifier: MIT
#
# Tests of functions of tools/bundle/install.sh, run as they are defined there,
# under set -euo pipefail as in install.sh, against stand-ins (no engine, no
# installation needed):
#   gmsh_command_ok  passes for a gmsh that prints the Version line of the
#                    bundle first and writes more after a pause (a gmsh that
#                    writes line by line on a loaded machine), fails for
#                    another version and for a gmsh that exits non-zero.
#
# Usage: tools/ci/installer_functions.sh
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

INSTALLER="$REPO/tools/bundle/install.sh"
WORK="$CI_WORK/installer-functions"
rm -rf "$WORK"
mkdir -p "$WORK/engine/bin"
# The function and the pin, from install.sh as it is.
GMSH_VERSION="$(sed -n 's/^GMSH_VERSION=//p' "$INSTALLER")"
[ -n "$GMSH_VERSION" ] || die "no GMSH_VERSION in $INSTALLER"
eval "$(sed -n '/^gmsh_command_ok() {$/,/^}$/p' "$INSTALLER")"
declare -F gmsh_command_ok >/dev/null || die "no gmsh_command_ok in $INSTALLER"
PREFIX="$WORK"

# stand_in VERSION STATUS: engine/bin/gmsh prints "Version : VERSION", pauses,
# prints ten more lines, and exits with STATUS.
stand_in() {
    cat > "$WORK/engine/bin/gmsh" <<EOF
#!/usr/bin/env bash
echo "Version       : $1"
sleep 0.3
for i in 1 2 3 4 5 6 7 8 9 10; do echo "Line \$i        : more output"; done
exit $2
EOF
    chmod 755 "$WORK/engine/bin/gmsh"
}

say "gmsh_command_ok"
stand_in "$GMSH_VERSION" 0
gmsh_command_ok || die "gmsh_command_ok fails for gmsh $GMSH_VERSION writing after its Version line (exit $?)"
echo "    passes: gmsh $GMSH_VERSION, more output after the Version line"
stand_in 4.0.0 0
! gmsh_command_ok || die "gmsh_command_ok passes for gmsh 4.0.0"
echo "    fails: another version"
stand_in "$GMSH_VERSION" 3
! gmsh_command_ok || die "gmsh_command_ok passes for a gmsh that exits 3"
echo "    fails: gmsh exits non-zero"
echo "installer functions: PASS"
