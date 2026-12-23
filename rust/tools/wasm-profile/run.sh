#!/bin/sh
# Build and run the WASM profile check container. Building needs network access.
set -eu
dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
engine=${PPARSE_CONTAINER_ENGINE:-docker}
image=${PPARSE_WASM_IMAGE:-pparse-wasm-profile:1}
"$engine" build -t "$image" "$dir"
"$engine" run --rm --network none "$image"
