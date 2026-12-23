#!/usr/bin/env bash
# Regenerate snapml.pb from snapml/dnn.proto (written for pparse; see the file header).
set -eu
cd "$(dirname "$0")"
protoc -I snapml --descriptor_set_out=snapml.pb snapml/dnn.proto
