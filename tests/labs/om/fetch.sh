#!/usr/bin/env bash
# fetch.sh DIR: download the public OM samples listed in FORMAT-om.md into DIR and check them.
set -eu
dir=$1; mkdir -p "$dir"; cd "$dir"
while read -r id name sum; do
    curl -sfL -o "$name.zip" "https://github.com/lutzroeder/netron/files/$id/$name.zip"
    unzip -oq "$name.zip" "$name" && rm -f "$name.zip"
    echo "$sum  $name" | sha256sum -c -
done <<'LIST'
7114899 hwhiaimodel-subgraph.om 1c2cda990c0ac4203b3bb4ea1c53da4b66ad096d907b7c7c21a1595040d46853
12787720 image_HDR_enhance.om 3df1e84f7785a7538880e09b17d4759390549b8c0dae369c143566881940d1d8
7104677 netron_issue_788.om 3fb95b0c1883c7b68f34dd2344f55a68df7c7ee0c1a80c1b5e2886723de9f15d
7104598 netron_issue_798.om 387265fe2dc38165ca0ea683330a09554e354544df6672f589bf762ca91db057
9892582 resnet50_issue_svp.om e3ed5e4aa1fb44f4b15400e2e76151f37cfaa211a74db5643379932ef2614ef3
12136842 yolov5s.om d9478fa5e80ab7e4721217fda08fa0ab22b24408bd4c0f404f026ab80e71f948
12981666 yolov8.om 6f423ee626c208f020627c2091dafd3a4e83d042472487f24c770850daa700df
LIST
