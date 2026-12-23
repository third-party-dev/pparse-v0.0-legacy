#!/usr/bin/env bash
# Regenerate msl{0,1,2}.json from the .fbs sources (flatc 23.5.26).
# mindspore/lite/schema/*.fbs of github.com/mindspore-ai/mindspore (Apache-2.0), unchanged:
#   msl0 = tag v1.0.0 (no file identifier), msl1 = v1.1.0 (MSL1), msl2 = v2.3.0 (MSL2).
# They are separate because the PrimitiveType union was renumbered between MSL1 and MSL2.
set -e
cd "$(dirname "$0")"
for name in msl0 msl1 msl2; do
    flatc --no-warnings -o . --binary --schema $name/model.fbs
    flatc --no-warnings -o . --strict-json --json ../reflection.fbs -- ./model.bfbs
    mv -f model.json $name.json
    rm -f model.bfbs
done
