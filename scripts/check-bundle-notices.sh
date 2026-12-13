#!/bin/bash
#
# Fails when the app bundle recipe does not copy LICENSE and THIRD-PARTY-NOTICES.md into Contents/Resources, or when
# either source file is missing. A pure check on the Makefile text: nothing is built.
#
#   scripts/check-bundle-notices.sh [recipe]      recipe defaults to src/app/Makefile
#   scripts/check-bundle-notices.sh --self-test   proves the check fails on a recipe that copies neither / only one
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

check() {
  local recipe="$1" rc=0
  for f in LICENSE THIRD-PARTY-NOTICES.md; do
    [ -s "$ROOT/$f" ] || { echo "MISSING: $f is absent or empty at the repository root" >&2; rc=1; }
    # a `cp` line of the recipe that names the file and ends in the bundle's Resources directory
    grep -E '^[[:space:]]*cp[[:space:]].*(^|[/ "])'"$f"'.*Contents/Resources' "$recipe" >/dev/null \
      || { echo "NOT COPIED: $recipe has no cp of $f into Contents/Resources" >&2; rc=1; }
  done
  return $rc
}

if [ "${1:-}" = "--self-test" ]; then
  tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
  printf 'app:\n\tcp x "$(APP)/Contents/Resources/"\n' > "$tmp/none.mk"
  printf 'app:\n\tcp "$(ROOT)/LICENSE" "$(APP)/Contents/Resources/LICENSE"\n' > "$tmp/one.mk"
  printf 'app:\n\tcp "$(ROOT)/LICENSE" "$(ROOT)/THIRD-PARTY-NOTICES.md" "$(APP)/Contents/Resources/"\n' > "$tmp/both.mk"
  if check "$tmp/none.mk" 2>/dev/null; then echo "self-test FAILED: a recipe with no copy passed" >&2; exit 1; fi
  if check "$tmp/one.mk" 2>/dev/null; then echo "self-test FAILED: a recipe with one copy passed" >&2; exit 1; fi
  check "$tmp/both.mk" || { echo "self-test FAILED: a recipe with both copies was rejected" >&2; exit 1; }
  echo "self-test ok"
  exit 0
fi

check "${1:-$ROOT/src/app/Makefile}"
echo "bundle recipe copies LICENSE and THIRD-PARTY-NOTICES.md"
