#!/usr/bin/env bash
# Regenerate schema.json from schema.fbs (flatc 23.5.26). schema.fbs is
# torch/csrc/jit/serialization/mobile_bytecode.fbs of github.com/pytorch/pytorch at 80451dcc395 (BSD-3-Clause), unchanged.
set -e
cd "$(dirname "$0")"
flatc -o . --binary --schema schema.fbs
flatc -o . --strict-json --json ../reflection.fbs -- ./schema.bfbs
rm -f schema.bfbs
