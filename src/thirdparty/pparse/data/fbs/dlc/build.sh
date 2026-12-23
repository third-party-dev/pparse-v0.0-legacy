#!/usr/bin/env bash
# Regenerate schema.json from schema.fbs (flatc 23.5.26).
# Usage: build.sh PATH/TO/reflection.fbs
# schema.fbs is tools/dlc.fbs of github.com/lutzroeder/netron (MIT, LICENSE.txt), unchanged; it is a
# reverse-engineered schema. It declares no root_type: pparse picks the root table by identifier and version.
set -e
cd "$(dirname "$0")"
reflection=$(realpath "$1")
flatc -o . --binary --schema schema.fbs
flatc -o . --strict-json --json "$reflection" -- ./schema.bfbs
rm -f schema.bfbs
