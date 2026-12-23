> Needs an NVIDIA GPU host. Tracked by the optional task `yannt-pgot`, separate from `yannt-1b9`, which
> assumes no GPU (2026-12-23).

# TensorRT plan envelope lab

[FORMAT-tensorrt.md](../../../docs/formats/FORMAT-tensorrt.md) describes the
observed layout and lists the unresolved fields. The lab reads public plans
as bytes and runs the SDK only on a generated MatMul.

## Replay public evidence

From this directory, run:

```sh
python3 -I replay.py
```

The twelve Hugging Face vectors use pinned repository revisions and HTTP
ranges of at most 4 KiB per request. The replay checks response offsets, total
size and window SHA-256 before testing the recorded layout. For GigaAM and
MobileSAM it also checks the embedded PE section bounds, export name and
certificate header against the enclosing `NAEL` range. Pass vector
names as positional arguments to replay a subset. These names are the keys
in [vectors.json](vectors.json).

To include the two Netron fixtures, place the referenced ZIPs from
`vectors.json` in a scratch directory under the names `retinaface.zip` and
`yolov8n.zip`. Run `python3 -I replay.py --archives /path/to/scratch` to replay
all fourteen. The script reads each exact ZIP member in memory and checks
its full SHA-256. It never extracts a filesystem path from a ZIP.

Add `--pparse` using a Python environment with pparse installed to compare
the results with the production parser. The parser's reader supplies only
the same recorded windows, including the embedded PE header ranges.

`pparse tensorrt payload --print PATH` adds the modern `NGNE` tensor
records, weight arena slot capacities and verified embedded CUDA bundles.
To compare five real payloads, save each directory-bounded `NGNE`
section as `NAME.NGNE` in a scratch directory and pass
`--payload-dir /path/to/scratch` to `replay.py`. The plan-relative
section offsets and lengths are in `vectors.json`. Add `plan_offset`
to get the source file position. The lab checks the section fingerprints
in `payload-vectors.json` before loading any payload. The replay checks
entry counts and stored coverage in every extracted NGNE fatbinary.

`match_weights.py DECODER.onnx DECODER.NGNE DECODER.THGW` reproduces the
public MobileSAM comparison with the lab-only `onnx` package. Use
MobileSAM-ONNX revision `b9c04f7aa9855152521728def8ac956f8746ed03`,
`fp16/decoder.onnx`, and the pinned TensorRT decoder in `vectors.json`
(`NGNE` at 44,244,696 for 10,421,580 bytes and `THGW` at 54,666,280
for 20,459,776 bytes). The checked-in `mobilesam-weights.oracle.json`
records aggregate results and three sample-specific anchor ranges.

## Build a controlled fixture on a GPU host

Use the same Linux x86-64 GPU for each run, for example an NVIDIA A100 with
a driver supported by all three selected images. Choose the exact image
digest after pulling each tag and preserve it alongside the output. NVIDIA
lists the SDK and CUDA versions and driver requirements for each tag.
[NVIDIA TensorRT container releases](https://docs.nvidia.com/deeplearning/frameworks/container-release-notes/index.html)

| Image | TensorRT | Purpose |
|---|---|---|
| `nvcr.io/nvidia/tensorrt:25.01-py3` | 10.8.0.43 | Compare with the public 10.8 plans |
| `nvcr.io/nvidia/tensorrt:25.09-py3` | 10.13.3.9 | Compare ordinary and version-compatible builds with the three-entry public plans |
| `nvcr.io/nvidia/tensorrt:26.06-py3` | 11.0.0.114 | Test the 11.x layout on a controlled fixture |

Install `onnx==1.23.2` in a lab-only host environment with supported Python.
Generate the input once and reuse it across SDK releases. The model has
one FP32 MatMul with a fixed `[1, 4]` input and a named `[4, 4]` initializer.

```sh
lab_out=$(mktemp -d)
python3 -I make_model.py "$lab_out/matmul.onnx"
sha256sum "$lab_out/matmul.onnx"
```

For each tag, select its digest and keep that release's plan and logs under
a distinct prefix. The following example builds and reads version metadata
for 11.0. Change `tag` to repeat the run for the other releases.

```sh
tag=26.06-py3
image_tag=nvcr.io/nvidia/tensorrt:$tag
docker pull "$image_tag"
image=$(docker image inspect --format '{{index .RepoDigests 0}}' "$image_tag")
printf '%s\n' "$image" > "$lab_out/$tag.image"
docker run --rm --network none --gpus device=0 \
  -v "$lab_out:/work" -e "FIXTURE_TAG=$tag" "$image" sh -ec '
    prefix="/work/$FIXTURE_TAG"
    nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv > "$prefix.gpu"
    /opt/tensorrt/bin/trtexec --onnx=/work/matmul.onnx --skipInference       --saveEngine="$prefix.plan" > "$prefix.build.log" 2>&1
    /opt/tensorrt/bin/trtexec --loadEngine="$prefix.plan" --getPlanVersionOnly       > "$prefix.version.log" 2>&1
    sha256sum "$prefix.plan" > "$prefix.sha256"
  '
```

For a second 10.13 plan, change the output prefix and add
`--versionCompatible` to the build command. Record whether an extra directory
entry appears. For a controlled wrapper comparison, prepend the same
encoding as the exporter, using a signed little-endian JSON length and
ASCII-escaped JSON. Use the original raw plan for the SDK version command.

```sh
python3 -I - "$lab_out/$tag.plan" <<'PY'
import json
import struct
import sys
from pathlib import Path

plan = Path(sys.argv[1])
metadata = json.dumps({"description": "pparse MatMul fixture"}).encode("ascii")
plan.with_suffix(".engine").write_bytes(
    struct.pack("<i", len(metadata)) + metadata + plan.read_bytes()
)
PY
```

For each fixture record the plan start, outer revision and producer tuple,
raw words and directory entries, and test each declared range against
the enclosing plan length. Sample the first and last bytes of each section
and every gap. Record any nested `ptrt` size word and both trailer markers
as observed. Capture unknown or differing values in the format reference.
The commands through ONNX generation were checked locally. SDK execution
is pending access to a GPU host.
