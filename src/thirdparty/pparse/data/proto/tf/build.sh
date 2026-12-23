#!/usr/bin/env bash
# Regenerate tf.pb. The .proto files are unchanged copies from github.com/tensorflow/tensorflow (tag v2.22.0, Apache-2.0).
set -eu
cd "$(dirname "$0")"
protoc -I . --include_imports --descriptor_set_out=tf.pb tensorflow/core/protobuf/saved_model.proto \
    tensorflow/core/protobuf/fingerprint.proto tensorflow/core/util/memmapped_file_system.proto
