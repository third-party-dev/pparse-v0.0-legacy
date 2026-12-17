#!/usr/bin/env bash
# Download the Samsung .nnc samples into an empty directory outside the repository and check their hashes.
# Source: exynos-eco/enn-sdk-samples, MIT, Copyright (c) 2023 Samsung Electronics Co. LTD.
#
#   bash fetch_samples.sh DIR            FSRCNN_x2.nnc only (414 KB)
#   bash fetch_samples.sh DIR all        all 11 files (97 MB)
#   bash fetch_samples.sh DIR NAME...    selected files, for example RIFE.nnc
set -euo pipefail

rev=ec3e58b324cbdcda65e566a36e20e80844290362
base=https://raw.githubusercontent.com/exynos-eco/enn-sdk-samples/$rev

dest=${1:?usage: fetch_samples.sh DIR [all | NAME...]}
shift
[ $# -gt 0 ] || set -- FSRCNN_x2.nnc
mkdir -p "$dest"

# sha256, application directory, file name
samples='
aaf82a9f4f896ec2afebd4b2a0ebe9b88bee9caaae78feced665d36034edd27d image-enhancement/FSRCNN_x2 FSRCNN_x2.nnc
1a36e24c91b33358a437d432cfc5e57a5ccde1a683ce80dd00a13fd00dbb0c37 image-enhancement/Real_ESRGAN_General_x4v3 Real-ESRGAN-General-x4v3.nnc
86178420fd602959dc552e870cb2058ca796b955e7f5e858f39b955a1d11ca44 object-detection/YOLOX_nano YOLOX_nano.nnc
b64ba2db5e1c5e94997044ece7a5dd77b8b651c0c0ca792221fc8d6819c9d158 gaze-estimation/Gaze_MobileNetV2 Gaze_MobileNetV2.nnc
04547801912281c8c72fdc4d66a0f4f2acd08b54b645d73cef3288a19c771131 pose-estimation/PoseNet_MobileNet PoseNet_MobileNet.nnc
00918370f278b35d44d073abce4978130d365357fc7ef7a7de01c92181e8a938 audio-classification YamNet.nnc
95bd80d3063f7027bb46f531c738c5aaf650b4252e9b7c2a64e4bb18e192ebec object-detection/NanoDet_EfficientLite0 NanoDet_EfficientLite0.nnc
089bd0a308711e337b85f3f644ad5ad81f7b07a867e8ff0195793bc8789744f9 video-enhancement RIFE.nnc
b9f0a9fa9ddb229948ad760ce845205fb2e1aafeff5bfdad3d4b8d9d4e87dd3a depth-estimation/MegaDepth MegaDepth.nnc
8d30491283618bb2d01d266f05e0c2162895f2dd89667df114998509f91824d8 image-classification/DenseNet121 DenseNet121.nnc
0b9e20db7b4accf9ba99a6e57e9d6d6d1531eed88296e156fc53c6ec7dfd0da8 drive-assistance YoloP_320x320_simplify_O2_SingleCore.nnc
'

fetch() {
    local hash=$1 app=$2 name=$3 out=$dest/$3
    if [ -f "$out" ] && echo "$hash  $out" | sha256sum --check --status; then
        echo "have    $name"
        return
    fi
    curl --fail --silent --show-error --location --proto '=https' --max-filesize 20000000 \
        --output "$out.part" "$base/$app/app/src/main/assets/$name"
    if ! echo "$hash  $out.part" | sha256sum --check --status; then
        rm -f "$out.part"
        echo "hash mismatch: $name" >&2
        exit 1
    fi
    mv -f "$out.part" "$out"
    echo "fetched $name"
}

for want in "$@"; do
    found=0
    while read -r hash app name; do
        [ -n "$hash" ] || continue
        if [ "$want" = all ] || [ "$want" = "$name" ]; then
            found=1
            fetch "$hash" "$app" "$name"
        fi
    done <<< "$samples"
    [ "$found" = 1 ] || { echo "unknown sample: $want" >&2; exit 2; }
done
