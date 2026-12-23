#!/usr/bin/env bash
# Regenerate mediapipe.pb. The .proto files are unchanged copies from github.com/google-ai-edge/mediapipe
# (commit 67251e976f74723d963cf9cc6f6b8f188ec7854f, Apache-2.0).
set -eu
cd "$(dirname "$0")"
protoc -I . --include_imports --descriptor_set_out=mediapipe.pb \
    mediapipe/framework/calculator.proto mediapipe/tasks/metadata/bundle_manifest.proto \
    mediapipe/tasks/cc/vision/face_geometry/proto/geometry_pipeline_metadata.proto
