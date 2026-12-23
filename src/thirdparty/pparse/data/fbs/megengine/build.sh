#!/usr/bin/env bash
# Regenerate schema.json and pack_model.json (flatc 23.5.26).
# Usage: build.sh PATH/TO/reflection.fbs
# From github.com/MegEngine/MegEngine (Apache-2.0, LICENSE.txt), unchanged: schema.fbs is
# ci/compatibility/fbs/V2-backup/schema_v2.fbs with its include files (the current src/ schema needs a
# generated opr_param_defs.fbs); pack_model.fbs is lite/src/parse_model/pack_model.fbs.
set -e
reflection=$(realpath "$1")
cd "$(dirname "$0")"
for name in schema pack_model; do
    flatc -o . --binary --schema $name.fbs
    flatc -o . --strict-json --json "$reflection" -- ./$name.bfbs
    rm -f $name.bfbs
done
