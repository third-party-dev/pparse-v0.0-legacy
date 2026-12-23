#!/usr/bin/env bash
# Regenerate schema.json and traininfo.json from the .fbs sources (flatc 23.5.26).
# schema.fbs is res/CircleSchema/0.10/circle_schema.fbs of github.com/Samsung/ONE at 342395fc0d6bf29e2ea939ef0a7eced18d677f81;
# traininfo.fbs is runtime/libs/circle-schema/include/circle_traininfo.fbs at 13084e4b734058cadc590e321c0b7669fbaf06df.
# Both are Apache-2.0 (headers kept, LICENSE.txt) and unchanged.
set -e
cd "$(dirname "$0")"
for name in schema traininfo; do
    flatc -o . --binary --schema $name.fbs
    flatc -o . --strict-json --json ../reflection.fbs -- ./$name.bfbs
    rm -f $name.bfbs
done
