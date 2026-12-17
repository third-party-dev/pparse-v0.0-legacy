#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
protoc -I . --include_imports --descriptor_set_out=metadata.pb runtime/proto/*_metadata.proto
