#!/usr/bin/env bash
# Build the binary .tosa samples from their JSON renderings with flatc; nothing here is imported by pparse.
# select_* and conv2d_* are Apache-2.0 examples from the TOSA serialization_lib (python/pytests/examples/), built
# with the 1.x schema; fc_v0.80 is written for these tests and built with the 0.80 schema.
set -eu
cd "$(dirname "$0")"
schemas=../../../src/thirdparty/pparse/data/fbs/tosa
for j in select_2048x2048x3_i8 conv2d_256x256x3_f32; do
  flatc -b --strict-json "$schemas/schema.fbs" "$j.json"
  sha256sum "$j.tosa"
done
flatc -b --strict-json "$schemas/schema_v0.fbs" fc_v0.80.json
sha256sum fc_v0.80.tosa
