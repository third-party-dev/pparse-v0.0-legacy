#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
flatc -o "$scratch" --binary --schema schema.fbs
flatc -o . --strict-json --json ../reflection.fbs -- "$scratch/schema.bfbs"
