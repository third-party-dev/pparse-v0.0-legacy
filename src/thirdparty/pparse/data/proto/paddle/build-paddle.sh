#!/usr/bin/env bash
# Rebuild paddle_framework.pb (the descriptor set pparse loads) from the vendored schema.
#
#   framework.proto            Paddle v3.4.0 (commit 9ec620dd44571852155d520574fb32ee04c4ec8d),
#                              paddle/fluid/framework/framework.proto, kept byte-identical to upstream.
#   op_compatible_map.patch    local addition: ProgramDesc field 3 (Paddle 1.x op_compatible_map)
#   paddle_framework.pb        output, written to ../paddle_framework.pb
#
# To refresh the schema: replace framework.proto with the new upstream file, check that the
# patch still applies, then re-run this script. Needs protoc and patch (dev tools only).
set -euo pipefail
cd "$(dirname "$0")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cp framework.proto "$work/framework.proto"
(cd "$work" && patch -p1 < "$OLDPWD/op_compatible_map.patch")
protoc --proto_path="$work" --include_imports \
  --descriptor_set_out="$(pwd)/../paddle_framework.pb" "$work/framework.proto"
echo "wrote $(cd .. && pwd)/paddle_framework.pb"
