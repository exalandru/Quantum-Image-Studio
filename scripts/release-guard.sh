#!/bin/bash
# Refuses a release build that could not be rebuilt or that would carry the wrong kind of version.
#   release-guard.sh "<make's $(origin PRERELEASE)>"
# 1. The kind of release is said explicitly: `make release PRERELEASE=rc.3`, or `PRERELEASE=` for a final. The default
#    marker of everyday builds is never trusted (a final built with it would announce itself as a test version).
# 2. This repository has no uncommitted change.
# 3. ../QuantumKit (taken by relative path) has no uncommitted change and sits exactly on the tag written in
#    QUANTUMKIT_VERSION, so the tag of this app records which QuantumKit it was built from.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; KIT="$ROOT/../QuantumKit"
fail() { echo "release refused: $*" >&2; exit 1; }
case "${1:-}" in
  "command line"|environment) ;;
  *) fail "say which kind of release: 'make release PRERELEASE=rc.N', or 'make release PRERELEASE=' for a final" ;;
esac
[ -z "$(git -C "$ROOT" status --porcelain)" ] || fail "this repository has uncommitted changes"
[ -f "$ROOT/QUANTUMKIT_VERSION" ] || fail "QUANTUMKIT_VERSION is missing"
WANT="$(tr -d '[:space:]' < "$ROOT/QUANTUMKIT_VERSION")"
[ -d "$KIT/.git" ] || fail "QuantumKit is not checked out at $KIT"
[ -z "$(git -C "$KIT" status --porcelain)" ] || fail "QuantumKit has uncommitted changes"
HAVE="$(git -C "$KIT" describe --tags --exact-match HEAD 2>/dev/null)" || fail "QuantumKit is not on a tag (QUANTUMKIT_VERSION asks for $WANT)"
[ "$HAVE" = "$WANT" ] || fail "QuantumKit is on $HAVE, QUANTUMKIT_VERSION asks for $WANT"
# 4. A final is signed with a Developer ID and notarized; a test version may still be ad-hoc.
case "${QUANTUM_SIGN_IDENTITY:-}" in
  "Developer ID Application: "*) ;;
  "") [ -n "${PRERELEASE-}" ] || fail "a final needs QUANTUM_SIGN_IDENTITY=\"Developer ID Application: NAME (TEAMID)\"" ;;
  *) fail "QUANTUM_SIGN_IDENTITY must be a 'Developer ID Application' identity" ;;
esac
echo "release guard: QuantumKit $HAVE, PRERELEASE='${PRERELEASE-}', signature: ${QUANTUM_SIGN_IDENTITY:-ad-hoc}"
