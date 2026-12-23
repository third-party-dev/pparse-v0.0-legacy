#!/usr/bin/env bash
# Render the TFLite metadata schemas (Apache-2.0, unchanged upstream copies) to reflection JSON with flatc.
# metadata_schema.fbs: github.com/tensorflow/tflite-support master 4e319052 (tensorflow_lite_support/metadata/),
# conversion_metadata.fbs: github.com/tensorflow/tensorflow master f3fae04b (tensorflow/compiler/mlir/lite/schema/).
set -eu
cd "$(dirname "$0")"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
for name in metadata_schema conversion_metadata; do
  flatc -o "$scratch" --binary --schema $name.fbs
  flatc -o . --strict-json --json ../reflection.fbs -- "$scratch/$name.bfbs"
done
