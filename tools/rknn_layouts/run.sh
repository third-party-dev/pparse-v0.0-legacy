#!/bin/sh
# run.sh SITE SCRATCH [PLATFORM...]: the whole matrix for one rknn-toolkit2 version (yannt-jtxy; docs/processes/rknn-layouts.md).
# SITE is a folder with the toolkit and what it imports, unpacked (pip install --no-deps --target SITE WHEELS...), for Python 3.11; its wheels are
# downloaded by hand, with the user's OK. SCRATCH is outside the repository: nothing of the toolkit, and nothing that it writes, enters it.
# Needs PYTHONPATH with both python folders and PPARSE_PLUGINS, as for the tests. JOBS (4): how many run at once.
set -eu
SITE=$(cd "$1" && pwd) SCRATCH=$2; shift 2
PLATFORMS=${*:-rk3562 rk3566 rk3568 rk3576 rk3588}
JOBS=${JOBS:-4}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$SCRATCH/converted"
SCRATCH=$(cd "$SCRATCH" && pwd)
for d in f16 int8; do python3 "$HERE/probes.py" "$SCRATCH/probes/$d" --dtype $d; done
# The toolkit runs in a container of its own with no network; probes.py's writer is not needed there.
podman run --rm --network=none --userns=keep-id --security-opt label=disable --memory 12g -e HOME=/tmp -e PYTHONPATH=/site -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$SITE:/site:ro" -v "$HERE:/tools:ro" -v "$SCRATCH:/scratch" -w /tmp docker.io/library/python:3.11-bookworm sh -c "
    for d in f16 int8; do n=0; while [ \$n -lt $JOBS ]; do
      python3 /tools/convert.py /scratch/probes/\$d /scratch/converted/\$d $PLATFORMS --part \$n/$JOBS > /scratch/convert.\$d.\$n.log 2>&1 & n=\$((n + 1))
    done; wait; done"
grep -h "converted" "$SCRATCH"/convert.*.log
for p in $PLATFORMS; do python3 "$HERE/solve.py" "$SCRATCH/converted" --platform "$p" --jobs "$JOBS" --out "$SCRATCH/solved-$p.json"; done
python3 "$HERE/report.py" "$SCRATCH"/solved-*.json
