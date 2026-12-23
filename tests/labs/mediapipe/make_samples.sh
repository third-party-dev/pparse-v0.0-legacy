#!/usr/bin/env bash
# Encode graph.pbtxt with protoc (independent of pparse) and wrap a bundle manifest.
set -eu
cd "$(dirname "$0")"
schemas=../../../src/thirdparty/pparse/data/proto/mediapipe; out=../../data/mediapipe
cp -f graph.pbtxt "$out/graph.pbtxt"
protoc -I $schemas --encode=mediapipe.CalculatorGraphConfig mediapipe/framework/calculator.proto <graph.pbtxt >"$out/graph.binarypb"
echo 'publisher: "pparse" bundle_id: "example" license: "Apache-2.0"' |
    protoc -I $schemas --encode=mediapipe.tasks.BundleManifest mediapipe/tasks/metadata/bundle_manifest.proto >"$out/manifest.pb"
printf 'canonical_mesh { vertex_type: VERTEX_PT primitive_type: TRIANGLE vertex_buffer: [0, 1, 2, 0.5, 0.25] index_buffer: [0, 0, 0] } procrustes_landmark_basis { landmark_id: 4 weight: 0.5 } input_source: FACE_LANDMARK_PIPELINE' |
    protoc -I $schemas --encode=mediapipe.tasks.vision.face_geometry.proto.GeometryPipelineMetadata \
        mediapipe/tasks/cc/vision/face_geometry/proto/geometry_pipeline_metadata.proto >"$out/geometry.binarypb"
