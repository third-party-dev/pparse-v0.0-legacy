#!/usr/bin/env bash
# Build the Paddle Lite .nb test files (written for the pparse tests) with flatc and the shipped schemas:
# tiny_v2.nb (meta_version 2: params header + one record per param, fb_offset 4/8/12) and
# tiny_v1.nb (meta_version 1: one CombinedParamsDesc). Copies land in tests/data/paddle_lite.
set -eu
cd "$(dirname "$0")"
schemas=../../../src/thirdparty/pparse/data/fbs/paddle_lite
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
flatc -o "$scratch" -b --strict-json "$schemas/framework.fbs" program.json
cp "$schemas/framework.fbs" "$scratch/"
for root in ParamDesc CombinedParamsDesc; do  # param.fbs has two root types: one copy per root
  grep -v '^root_type' "$schemas/param.fbs" > "$scratch/$root.fbs"
  echo "root_type paddle.lite.fbs.proto.$root;" >> "$scratch/$root.fbs"
done
for i in 0 1 2; do flatc -o "$scratch" -b --strict-json "$scratch/ParamDesc.fbs" param$i.json; done
flatc -o "$scratch" -b --strict-json "$scratch/CombinedParamsDesc.fbs" combined.json
python3 assemble.py "$scratch"
mkdir -p ../../data/paddle_lite
cp -f "$scratch/tiny_v2.nb" "$scratch/tiny_v1.nb" ../../data/paddle_lite/
sha256sum ../../data/paddle_lite/*.nb
