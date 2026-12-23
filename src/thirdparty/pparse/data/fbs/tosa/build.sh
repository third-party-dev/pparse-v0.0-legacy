#!/usr/bin/env bash
# Render schema.json (TOSA 1.x, current) and schema_v0.json (TOSA 0.80, tag v0.80.1 of the serialization_lib
# mirror github.com/meta-pytorch/tosa_serialization_lib-mirror) from their .fbs files with flatc.
set -eu
cd "$(dirname "$0")"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
for name in schema schema_v0; do
  flatc -o "$scratch" --binary --schema $name.fbs
  flatc -o . --strict-json --json ../reflection.fbs -- "$scratch/$name.bfbs"
done
