# Adding the tag table of a TensorRT version

The layer records of a TensorRT plan are tagged with type ids from TensorRT's private serializer. The ids move between versions: a
convolution is 0x8094 in revision 0 and 0x8082 in revision 0xF0. NVIDIA publishes no table. yanntnxt names a layer's kind only from
the index `packages/yanntnxt/python/thirdparty/yanntnxt/data/tensorrt-tags.json`, and only for the exact version that wrote the plan.
A version that is not in the index keeps its raw tags (`tensorrt:0x8082`). This document is the procedure to repeat whenever a new
version appears (yannt-kdf7). The tables themselves are yannt-4fb7.

The tools are in `packages/ppnxt/tools/tensorrt_tags`. They read plans with ppnxt and yanntnxt, so run them with:

```sh
export PYTHONPATH=packages/yanntnxt/python:packages/ppnxt/python PPARSE_PLUGINS=<plugins>:packages/ppnxt/bundles
T=packages/ppnxt/tools/tensorrt_tags
```

## Licence: personal research only

TensorRT is distributed under NVIDIA's TensorRT Software License Agreement, which restricts reverse engineering,
decompiling and disassembling the software. The tags and layouts here may be derived by any means, including static
analysis of `libnvinfer`, but **only for personal research**. Do not publish or share results that come from reverse
engineering TensorRT: tables, notes, or code derived from it. Check the agreement shipped with the TensorRT version at
hand before using its results anywhere else.

## The index

```json
{"format": 1, "versions": [
  {"producer": "10.16.1.11", "revision": 240, "arch": null, "shares": null,
   "provenance": {"date": "…", "source": "…", "probe_set": "…", "gpu": "…"},
   "tags": {"0x8082": {"layer": "Convolution", "method": "inferred", "observations": 12, "evidence": ["plan: layer …"]}}}]}
```

- **Key.**
  - `producer` is the four producer bytes at +24 of an `ftrt` plan, written `a.b.c.d`. It is `null` for a raw `ptrt` plan, which has
    none.
  - `revision` is the serialization revision of the `ptrt` record that holds the stream.
  - `arch` is the GPU architecture. It stays `null` until two architectures have been compared (see "Open points").
  - Marketing names are never keys.
- **`shares`**: `[producer, revision]` of a version whose table is the same. It is set only from an inspector table, since an
  inferred table is never whole.
- **`method`**: `inspector` (joined to trtexec's layer info, reliable) or `inferred` (from ONNX origins, replaced when the inspector
  runs).
- **No guessing.** A tag with no evidence is not listed. In the analytic, a known `layer` becomes the ONNX operator where the layer
  type maps to exactly one (`Convolution` → `Conv`), and otherwise `tensorrt:<layer type>`, with the attributes `layer_type` and
  `layer_type_inferred`.

## Steps

1. **Trigger.**
   - A TensorRT release (release notes, a new NGC `tensorrt` container tag, a new pip wheel).
   - A plan whose version the index lacks. `python3 $T/coverage.py PLAN` says "tags of TensorRT <version> (revision N) are not known".
   - A serialization revision the parser has not seen.
2. **Identify.**
   - `python3 $T/coverage.py PLAN` prints the plan's key (producer, revision).
   - Note the GPU architectures the release supports.
3. **Get the release. This needs the user's OK each time.**
   - Pull `nvcr.io/nvidia/tensorrt:<YY.MM>-py3`, or install the wheel in a fresh container.
   - Nothing of TensorRT goes into the repository: its licence does not allow redistributing its binaries.
   - Plans built from our own probe models are ours. Still, check before committing one.
4. **Build probes (GPU host).**
   - In the container, run `build_probes.sh VERSION PROBES_DIR SCRATCH`.
   - It builds each probe ONNX model in FP32, FP16, INT8 and FP8 with
     `trtexec --profilingVerbosity=detailed --exportLayerInfo`.
   - It writes `PLAN:LAYERS.json` pairs to `SCRATCH/VERSION/pairs.txt`.
   - Add probe models for the operators that are new in the release first (see the release notes).
5. **Extract.**
   - With a GPU: `python3 $T/inspector.py --out candidate.json --arch sm_XX $(cat SCRATCH/VERSION/pairs.txt)`.
   - Without a GPU (step 10): `python3 $T/infer.py --out candidate.json PLAN... [--onnx SOURCE.onnx]...`.
   - Both stop with "the walk does not reach the trailer: the format changed" when a plan's stream is not read to its end. Open a
     parser issue before going on.
6. **Compare and review.**
   - `python3 $T/compare.py candidate.json` prints each tag against the nearest known version: same producer, else same major.minor
     and revision, else same revision.
   - Tags are classed as `same`, `renumbered`, `new`, `changed`, `not seen` or `unsettled`.
   - The exit code is 2 when any tag changed meaning. Between versions that may be real, since tags move. A person, or an agent,
     looks at every `changed` before going on.
   - Unsettled tags (layers that disagree, no origins, too few observations) stay raw.
7. **Update the index.**
   - Run `python3 $T/update.py candidate.json --source "<container tag or plans>" --gpu <name> --probe-set <version>`.
   - It adds the version with its provenance, or marks it as sharing a table when an inspector table equals one already there.
   - It settles inferred entries with inspector ones, and never the other way round.
   - It refuses a tag whose layer type would change within one version, and then writes nothing.
8. **Verify.**
   - Run the tensorrt analytic tests: `test_chips.TensorRt` and `test_tensorrt_tags` in packages/yanntnxt/python/tests.
   - Run `python3 $T/coverage.py` on the plans of that version kept in scratch. The share of named layers should go up, and no layer
     should change meaning.
9. **Record.**
   - Add a note on the bd issue: version, coverage (the output of `coverage.py`), and anything unsolved.
10. **No GPU available.**
    - Do steps 1 and 2.
    - Then use the inferred method on public plans of that version: `infer.py`, with `--onnx` when the source model is known.
    - The entries are marked `inferred`.
    - Leave a bd issue for the GPU run (yannt-pgot is the GPU host).

## The inferred method

- **Where the operator comes from.** A layer of a 0xF0 plan cites the ONNX nodes it came from. A node's operator is the one the
  source ONNX gives it, or else the last part of its name when that is an ONNX operator (`/model.0/conv/Conv`).
- **The anchor.** A layer's anchor is its one non-pointwise operator. A fused Conv + Sigmoid + Mul is a convolution.
- **When a tag is named.**
  - It needs at least two observations (`--least`), and every layer of the tag must have the same anchor.
  - Layers of pointwise operators only, reformat copies (no origins), and layers with two kinds of anchor leave their tag unsettled.
- **What it cannot do.** Revision-0 plans have no origins, so the method needs the kernel names the plan stores, and those are not yet
  linked to layers (yannt-1b9.5). So for revision 0 only the inspector works.

## Dry run (2026-12-25)

It was run on the synthetic fixtures `tagged.trt` (raw, revision 0) and `tagged-modern.engine` (10.8.0.43, revision 0xF0), against a
copy of the index:
- `infer.py --least 1` named 0x8082 Convolution for 10.8.0.43 from the origins `/m/conv/Conv` and `/m/act/Sigmoid`. It left the copy
  layer (0x807c) unsettled, and all of revision 0 too, since it has no origins.
- `compare.py` found 10.16.1.11 rev 240 as the nearest version, with 0x8082 the same there.
- `update.py` added 10.8.0.43 with its own table, since an inferred table does not share.
- `coverage.py` then named 1 of 2 layers of tagged-modern.engine and 1 of 4 of tagged.trt.

The whole run takes seconds. A real version's time is in step 4. The aim is well under an hour of builds per version.

## Open points

- **Tags do not depend on the GPU architecture, as far as was seen** (2026-12-26, yannt-4fb7.1). One model built with TensorRT 9.2.0.5
  for A100, RTX 3090 and RTX 4090 (Tencent-Hunyuan/TensorRT-engine) has 324 layers in each plan: the 82 layer names that all three have
  carry the same tags, and each tag occurs equally often. So `arch` stays `null`, and plans of any architecture use one table. It is one
  version with 4 different tags. An inspector run on two architectures would settle it.
- **TensorRT-RTX is no way round the GPU** (yannt-4fb7.3). It builds an engine without one, but another format: magic `vtrt`, inner
  `ptrt` of revision 100. Its stream is written the same way, but a whole model is one compiled layer (`ForeignNode[...]`), so it says
  nothing about the tags of TensorRT's layers.
- **Probe models.** They are ONNX files we write ourselves: conv in its forms, matmul and gemm, pooling, pointwise, softmax,
  layernorm, attention, resize, concat, slice, shuffle, reduce, gather, scatter, topk. Writing them needs the `onnx` package or a
  hand-written protobuf writer. That is not done yet, and is the first part of the first GPU run.
