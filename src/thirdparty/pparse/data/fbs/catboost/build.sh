#!/usr/bin/env bash
# Regenerate schema.json / ctr_schema.json from the .fbs files (flatc 23.5.26).
# Usage: build.sh PATH/TO/reflection.fbs   (reflection/reflection.fbs of the flatbuffers sources)
# The .fbs files are upstream catboost (Apache-2.0, LICENSE.txt) with only the include paths shortened.
set -e
cd "$(dirname "$0")"
reflection=$(realpath "$1")
for pair in model:schema ctr_data:ctr_schema; do
    flatc -I . -o . --binary --schema "${pair%:*}.fbs"
    flatc -o . --strict-json --json "$reflection" -- "./${pair%:*}.bfbs"
    mv -f "${pair%:*}.json" "${pair#*:}.json"
    rm -f "${pair%:*}.bfbs"
done
