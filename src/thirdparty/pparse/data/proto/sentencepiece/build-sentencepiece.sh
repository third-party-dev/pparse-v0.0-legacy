#!/usr/bin/env bash
# Rebuild sentencepiece_model.pb (the descriptor set pparse loads) from the vendored schema.
#
#   sentencepiece_model.proto  google/sentencepiece master (src/sentencepiece_model.proto, Apache-2.0),
#                              accessed 2026-12-04, kept byte-identical to upstream.
#   self_test_data.patch       local addition: ModelProto field 4 (SelfTestData), reserved upstream but
#                              present in older real files.
#   sentencepiece_model.pb     output, written to ../sentencepiece_model.pb
#
# To refresh the schema: replace the .proto with the new upstream file, check that the patch
# still applies, then re-run this script. Needs protoc and patch (dev tools only).
set -euo pipefail
cd "$(dirname "$0")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cp sentencepiece_model.proto "$work/sentencepiece_model.proto"
(cd "$work" && patch -p1 < "$OLDPWD/self_test_data.patch")
protoc --proto_path="$work" --include_imports \
  --descriptor_set_out="$(pwd)/../sentencepiece_model.pb" "$work/sentencepiece_model.proto"
echo "wrote $(cd .. && pwd)/sentencepiece_model.pb"
