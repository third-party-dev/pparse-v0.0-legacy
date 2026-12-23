#!/usr/bin/env bash
# Regenerate schema.json from schema.fbs (flatc 23.5.26).
# Usage: build.sh PATH/TO/reflection.fbs
# schema.fbs is esp-dl/fbs_loader/espdl.fbs of github.com/espressif/esp-dl (MIT, LICENSE.txt), unchanged.
set -e
cd "$(dirname "$0")"
reflection=$(realpath "$1")
flatc -o . --binary --schema schema.fbs
flatc -o . --strict-json --json "$reflection" -- ./schema.bfbs
rm -f schema.bfbs
