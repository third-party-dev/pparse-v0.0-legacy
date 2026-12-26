#!/bin/sh
# build.sh OUT: build pparse-web and the json and safetensors plugins for wasm, and put the demo with them in OUT (yannt-bf5g).
# Then serve OUT over HTTP (python3 -m http.server -d OUT) and open demo.html. Run from this folder.
set -eu
OUT=$1
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/../rust"
RUSTFLAGS="-C target-feature=+sign-ext,+nontrapping-fptoint,+bulk-memory,+multivalue" \
  cargo build --offline --release --target wasm32v1-none -p pparse-web -p pparse-plugin-json -p pparse-plugin-safetensors
T=${CARGO_TARGET_DIR:-target}/wasm32v1-none/release
mkdir -p "$OUT/plugins"
cp -f "$T/pparse_web.wasm" "$OUT/"
cp -f "$T/pparse_plugin_json.wasm" "$OUT/plugins/json.wasm"
cp -f "$T/pparse_plugin_safetensors.wasm" "$OUT/plugins/safetensors.wasm"
cp -f "$HERE/demo.html" "$HERE/worker.mjs" "$HERE/pparse.mjs" "$OUT/"
echo "$OUT/demo.html"
