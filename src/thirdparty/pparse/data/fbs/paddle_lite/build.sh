#!/usr/bin/env bash
# Render the Paddle Lite FlatBuffers schemas (Paddle-Lite develop 8c07d68f8508,
# lite/model_parser/flatbuffers/{framework,param}.fbs, Apache-2.0, unchanged) to reflection JSON with flatc.
# param.fbs declares two root types (ParamDesc, CombinedParamsDesc): each gets its own rendering, made from a
# temporary copy that keeps one root_type line.
set -eu
cd "$(dirname "$0")"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cp framework.fbs "$scratch/"
flatc -o "$scratch" --binary --schema "$scratch/framework.fbs"
flatc -o . --strict-json --json ../reflection.fbs -- "$scratch/framework.bfbs"
for root in ParamDesc CombinedParamsDesc; do
  grep -v '^root_type' param.fbs > "$scratch/$root.fbs"
  echo "root_type paddle.lite.fbs.proto.$root;" >> "$scratch/$root.fbs"
  flatc -o "$scratch" --binary --schema "$scratch/$root.fbs"
  flatc -o . --strict-json --json ../reflection.fbs -- "$scratch/$root.bfbs"
done
