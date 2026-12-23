#!/usr/bin/env bash
# Regenerate MNN.json from the .fbs files (flatc 23.5.26).
# Usage: build.sh PATH/TO/reflection.fbs
# The .fbs files are schema/default/ of github.com/alibaba/MNN (Apache-2.0), unchanged;
# MNN.fbs, CaffeOp.fbs and TensorflowOp.fbs were refreshed from master on 2026-12-22.
set -e
reflection=$(realpath "$1")
cd "$(dirname "$0")"
flatc -o . --binary --schema MNN.fbs
flatc -o . --strict-json --json "$reflection" -- ./MNN.bfbs
rm -f MNN.bfbs
