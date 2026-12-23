#!/usr/bin/env bash
# Rebuild the .spm.fb samples from their JSON sources (see README.md).
set -euo pipefail
cd "$(dirname "$0")"
schema=../../../src/thirdparty/pparse/data/fbs/sentencepiece_lite/schema.fbs
for name in unigram bpe; do
    flatc -b -o . "$schema" "$name.json"
    mv -f "$name.bin" "$name.spm.fb"
done
