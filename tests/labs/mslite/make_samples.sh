#!/usr/bin/env bash
# Write tests/data/mslite/*.ms with flatc (23.5.26), a writer independent of pparse, from the official schemas.
set -e
cd "$(dirname "$0")"
schemas=$(realpath ../../../src/thirdparty/pparse/data/fbs/mslite); out=$(realpath ../../data/mslite)
for name in msl2 msl2_v13 msl1; do
    flatc --no-warnings -o "$out" -b "$schemas/${name%%_*}/model.fbs" "$name.json"
done
