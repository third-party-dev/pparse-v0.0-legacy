#!/bin/sh
# build_probes.sh VERSION PROBES_DIR OUT_DIR: on a GPU host, inside the TensorRT container of VERSION (step 4 of
# docs/processes/tensorrt-tags.md), build every probe model in each precision with the engine inspector's layer info.
# Nothing of TensorRT is written into the repository: OUT_DIR is a scratch folder named after the version.
set -eu
VERSION=$1 PROBES=$2 OUT=$3/$1
mkdir -p "$OUT"
trtexec --version > "$OUT/trtexec-version.txt" 2>&1 || true
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader > "$OUT/gpu.txt"
for model in "$PROBES"/*.onnx; do
  name=$(basename "$model" .onnx)
  for precision in fp32 fp16 int8 fp8; do
    case $precision in fp32) flag="" ;; fp16) flag="--fp16" ;; int8) flag="--int8" ;; fp8) flag="--fp8" ;; esac
    plan="$OUT/$name.$precision.plan"
    if trtexec --onnx="$model" $flag --saveEngine="$plan" --profilingVerbosity=detailed --exportLayerInfo="$plan.layers.json" --skipInference > "$plan.log" 2>&1; then
      echo "$plan:$plan.layers.json"
    else
      echo "# $name $precision: not built (see $plan.log)" >&2
    fi
  done
done > "$OUT/pairs.txt"
echo "built $(wc -l < "$OUT/pairs.txt") plans; next: python3 inspector.py --out candidate.json --arch sm_XX \$(cat $OUT/pairs.txt)"
