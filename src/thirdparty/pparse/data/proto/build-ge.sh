#!/usr/bin/env bash
# Regenerate ge_ir.pb and ge_task.pb (OM model files). ge_ir.proto and ge_task.proto (task.proto upstream) are
# unchanged copies from metadef/proto of github.com/Ascend/parser (commit fc02ad76, Apache-2.0, see the file headers).
set -eu
cd "$(dirname "$0")"
protoc -I . --descriptor_set_out=ge_ir.pb ge_ir.proto
protoc -I . --descriptor_set_out=ge_task.pb ge_task.proto
