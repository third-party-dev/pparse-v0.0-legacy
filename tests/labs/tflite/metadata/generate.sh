#!/usr/bin/env bash
# Build the nested metadata test vectors from their JSON with flatc (written for the pparse tests).
# model_metadata.tflitemeta: TFLite Support ModelMetadata (file identifier M001); conversion_metadata.bin: the
# converter's CONVERSION_METADATA. Both are embedded into a tiny model by tests/unit/test_tflite_metadata.py.
set -eu
cd "$(dirname "$0")"
schemas=../../../../src/thirdparty/pparse/data/fbs/tflite_metadata
flatc -b --strict-json "$schemas/metadata_schema.fbs" model_metadata.json
flatc -b --strict-json "$schemas/conversion_metadata.fbs" conversion_metadata.json
sha256sum model_metadata.tflitemeta conversion_metadata.bin
