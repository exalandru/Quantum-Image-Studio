#!/bin/bash
# Signing, notarization and stapling for a suite app and its disk image. The same file in every app repository.
#
#   sign.sh app "<path>.app"     sign the bundle inside-out; with QUANTUM_NOTARIZE=1 also notarize and staple it
#   sign.sh dmg "<path>.dmg"     sign the image; with QUANTUM_NOTARIZE=1 also notarize and staple it
#
# QUANTUM_SIGN_IDENTITY  unset or empty: ad-hoc signature (everyday builds; Gatekeeper asks "Open Anyway").
#                        "Developer ID Application: NAME (TEAMID)": hardened runtime and a secure timestamp, as
#                        notarization requires.
# QUANTUM_NOTARIZE=1     needs a Developer ID identity and the keychain profile QUANTUM_NOTARY_PROFILE (default
#                        "quantum-notary", created once with `xcrun notarytool store-credentials quantum-notary`).
set -euo pipefail
MODE="${1:-}"; TARGET="${2:-}"
ID="${QUANTUM_SIGN_IDENTITY:-}"; NOTARIZE="${QUANTUM_NOTARIZE:-}"; PROFILE="${QUANTUM_NOTARY_PROFILE:-quantum-notary}"
fail() { echo "sign.sh: $*" >&2; exit 1; }
[ -e "$TARGET" ] || fail "no such file: $TARGET"
if [ -n "$ID" ]; then OPTS=(--force --sign "$ID" --options runtime --timestamp); else OPTS=(--force --sign -); fi
if [ "$NOTARIZE" = 1 ]; then
  case "$ID" in "Developer ID Application: "*) ;; *) fail "QUANTUM_NOTARIZE=1 needs QUANTUM_SIGN_IDENTITY=\"Developer ID Application: NAME (TEAMID)\"" ;; esac
fi

notarize() {   # <file to submit> <bundle or image to staple>
  xcrun notarytool submit "$1" --keychain-profile "$PROFILE" --wait | tee "$1.notary.log"
  grep -q "status: Accepted" "$1.notary.log" || fail "notarization was not accepted: see $1.notary.log (xcrun notarytool log <id> --keychain-profile $PROFILE)"
  rm -f "$1.notary.log"
  xcrun stapler staple "$2"
  xcrun stapler validate "$2"
}

case "$MODE" in
app)
  MAIN="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleExecutable' "$TARGET/Contents/Info.plist")"
  # Everything in a nested-code location is signed on its own first (helpers, engines, their resource bundles, the Metal
  # library beside them), then the app seals them. No --deep: it would sign with the wrong options and hide a miss.
  for dir in Frameworks PlugIns XPCServices Helpers MacOS; do
    [ -d "$TARGET/Contents/$dir" ] || continue
    while IFS= read -r -d '' item; do
      [ "$item" = "$TARGET/Contents/MacOS/$MAIN" ] && continue
      codesign "${OPTS[@]}" "$item"
    done < <(find "$TARGET/Contents/$dir" -mindepth 1 -maxdepth 1 -print0)
  done
  codesign "${OPTS[@]}" "$TARGET"
  codesign --verify --deep --strict "$TARGET"
  if [ "$NOTARIZE" = 1 ]; then
    ZIP="$(dirname "$TARGET")/.notarize-$$.zip"
    ditto -c -k --keepParent "$TARGET" "$ZIP"
    notarize "$ZIP" "$TARGET"; rm -f "$ZIP"
    spctl --assess --type execute "$TARGET"
  fi
  ;;
dmg)
  codesign "${OPTS[@]}" "$TARGET"
  if [ "$NOTARIZE" = 1 ]; then
    notarize "$TARGET" "$TARGET"
    spctl --assess --type open --context context:primary-signature "$TARGET"
  fi
  ;;
*) fail "usage: sign.sh app|dmg <path>" ;;
esac
