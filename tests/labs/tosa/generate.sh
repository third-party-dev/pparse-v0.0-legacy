#!/usr/bin/env bash
# Build the binary .tosa samples from the JSON renderings (Apache-2.0 examples from the TOSA
# serialization_lib mirror, python/pytests/examples/). flatc only; nothing here is imported by pparse.
set -eu
cd "$(dirname "$0")"
schema=../../../src/thirdparty/pparse/data/fbs/tosa/schema.fbs
for j in select_2048x2048x3_i8 conv2d_256x256x3_f32; do
  flatc -b --strict-json "$schema" "$j.json"
  sha256sum "$j.tosa"
done
