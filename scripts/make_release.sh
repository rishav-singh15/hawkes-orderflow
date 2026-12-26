#!/usr/bin/env bash
# Builds hawkes-orderflow.zip from committed files only, then proves in a clean folder that a stranger can run it.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
NAME=${1:-hawkes-orderflow}
[ -z "$(git status --porcelain)" ] || { echo "Commit or remove these first:"; git status --short; exit 1; }
if git ls-files | grep -E '\.(parquet|zip|csv|bin)$'; then echo "Data files are committed. Remove them."; exit 1; fi
if git grep -nE 'cite: ?[0-9]|/Users/|/home/[a-z]|TODO' -- ':!scripts/make_release.sh'; then echo "Clean up the lines above."; exit 1; fi
rm -f "$NAME.zip"
git archive --format=zip --prefix="$NAME/" -o "$NAME.zip" HEAD
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
unzip -q "$NAME.zip" -d "$TMP"
bash "$TMP/$NAME/scripts/check.sh"
echo "OK: $NAME.zip ($(du -h "$NAME.zip" | cut -f1))"
