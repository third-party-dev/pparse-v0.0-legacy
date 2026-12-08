# FORMAT: tensorrt

Status: identified   Updated: 2026-12-04
(identified = 24-byte header and the optional Ultralytics prefix checked on 2 public samples, first/last 4 KiB only; the body is undocumented)
Blocked: proprietary undocumented body (NVIDIA publishes no plan layout); engines are device-, OS- and TensorRT-version-locked; needs toolchain (TensorRT + NVIDIA GPU) to produce differential samples
Producer(s): TensorRT builder (`IBuilder::buildSerializedNetwork`, `trtexec --saveEngine`), wrappers: Ultralytics export, Torch-TensorRT, TensorRT-LLM `trtllm-build`, Triton (consumer, `model.plan`)        Extensions: .engine .plan .trt (also seen: .trtmodel)        Backlog: TASK-62

Scope: "tensorrt" here means the **serialized engine / plan** written by
`IHostMemory` serialization (`.engine`, `.plan`, `.trt`), plus the related
artifacts asked about in TASK-62: the **timing cache** (serialized
`ITimingCache`) and **weight-stripped / refittable** plans. There is no
separate public "refit weights" file format: refit weights come from the
application or from the original ONNX model (see Companion files).

Correction to `ident/extensions.py` (entry `tensorrt`, line 736-749): the
extension list there is copied from Netron's registration
(`source/view.js:7290`), which is a broad "try this reader" list (`.onnx`,
`.pb`, `.pt`, `.pth`, `.txt`, `.bin`, `.uff`, ...). Those are not TensorRT
extensions; Netron's real gate is the magic (`/^ptrt/`, `/^ftrt/`, same
line). Real TensorRT extensions are `.engine`, `.plan`, `.trt` (sources
below). `.engine` is also listed for `om` and `uff` in `extensions.py`
(lines 563, 832); for TensorRT the magic is the discriminator. The note
"Serialization format: .plan binary engine files" is right in substance.

## Sources
| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| Netron `source/tensorrt.js` (local checkout dd82f5d, accessed 2026-12-04) | RE-with-evidence | magic `ptrt`/`ftrt` (l.67), optional u32-length + `{` JSON prefix skip (l.55-57), 24-byte header with a version u32 at +4 and two field orders by version (l.91-108), a second "TensorRT FlatBuffers" container heuristic (l.122-145) | MIT. Netron itself stops after the header: "File contains undocumented TensorRT engine data" (l.118). No schema. |
| Netron `test/models.json` l.8014-8029 | RE samples | 2 public engines, both flagged "undocumented" | links issue lutzroeder/netron#725 |
| Netron `source/pytorch.js` l.1841-1845 | RE | Torch-TensorRT `__torch__.torch.classes.tensorrt.Engine` `__setstate__` field order: abi_target, name, device, engine, input_binding_names, output_binding_names, hw_compatible, serialized_metadata, target_platform | engine bytes embedded in TorchScript / ExportedProgram |
| NVIDIA TensorRT docs, Engine Compatibility https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html (11.x, accessed 2026-12-04) | official | plan records TensorRT major/minor/patch/build and compute capability; `kVERSION_COMPATIBLE` embeds a lean runtime in the plan; `kEXCLUDE_LEAN_RUNTIME`; hardware compat `kAMPERE_PLUS`, `kSAME_COMPUTE_CAPABILITY`; cross-platform `setRuntimePlatform`; "engines contain executable code" | No byte layout. |
| NVIDIA TensorRT docs, Refitting an Engine https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/refitting-engines.html (accessed 2026-12-04) | official | `kSTRIP_PLAN` (with `kREFIT`/`kREFIT_IDENTICAL`), serialization flags `kEXCLUDE_WEIGHTS`, `kINCLUDE_REFIT`; weights resupplied via `setNamedWeights` or `IParserRefitter::refitFromFile` on the identical ONNX model | No separate weights-file format. |
| NVIDIA TensorRT docs, Optimization (timing cache) https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html (accessed 2026-12-04) | official | timing cache is serializable; holds per-tactic latencies; "specific to the targeted device, CUDA, TensorRT versions, and BuilderConfig"; contains JIT-compiled code by default (`kDISABLE_COMPILATION_CACHE`) | No byte layout. |
| NVIDIA forum threads, e.g. https://forums.developer.nvidia.com/t/error-code-1-serialization-serialization-assertion-plan-header-magictag-rt-kplan-magic-tag-failed/300099 | folklore (runtime error text) | runtime checks `plan->header.magicTag == rt::kPLAN_MAGIC_TAG` | confirms a "header" with a "magicTag" field; value not stated |
| Ultralytics `ultralytics/utils/export/engine.py` l.494-499 (raw main, accessed 2026-12-04) | official (for that wrapper) | writes `len(json)` as 4-byte little-endian signed int, then the JSON metadata, then the raw engine | AGPL-3.0 (facts only). Note: length is `len()` of the Python str (characters), not of the UTF-8 bytes. |
| Triton `docs/user_guide/model_repository.md` (raw main, accessed 2026-12-04) | official | "A TensorRT Plan is a single file that by default must be named model.plan" | BSD-3 |
| PyTorch Torch-TensorRT v2.12 export/serialization docs https://docs.pytorch.org/TensorRT/v2.12.0/contributors/export_serialization.html | official | engine bytes stored as constant attributes in ExportedProgram (`.ep`); also standalone `.trt`/`.engine` output; Torch-TensorRT + TRT version + SM recorded | |
| TensorRT-LLM legacy checkpoint docs https://nvidia.github.io/TensorRT-LLM/latest/legacy/architecture/checkpoint.html + forum report | official / folklore | engine dir = `config.json` + `rank<N>.engine` (one per GPU rank) | engine-dir layout only from a user report |

No public schema, spec, Kaitai/ImHex pattern or reverse-engineering
write-up of the plan body was found. NVIDIA's runtime is closed source; the
open NVIDIA/TensorRT GitHub repo (Apache-2.0) has the public headers
(`NvInfer.h`: enums such as `BuilderFlag`, `SerializationFlag`,
`DataType`) and plugins/parsers, not the serializer. No vendor material
marked confidential was read.

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| header u32@+4 = 0x00, 0x2B | unknown TensorRT versions | field order after +8: u32, u64 size (Netron l.95-99) | yolov8n.engine has 0x00 |
| header u32@+4 = 0x57, 0x59, 0x60, 0x61 | unknown TensorRT versions | field order after +8: u64 size, u32 (Netron l.101-107) | retinaface_1.trt has 0x60 |

The mapping of this header version value to TensorRT releases is not
published (unconfirmed; Netron rejects other values, l.109-112). The docs
say the plan records TensorRT major/minor/patch/build and the compute
capability, but where they live in the body is unknown. TensorRT-RTX
(separate product, own engines, not compatible between releases per
https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/engine-compatibility.html,
unconfirmed) is out of scope here; see Open questions.

## Samples
| File | sha256 | Size | Version | Source | License | Produced by |
| --- | --- | --- | --- | --- | --- | --- |
| retinaface_1.trt | 4b7cdd0bf914e58cb30a34453102c238fcc4bbb71ff1466a4ac997ff85872874 | 2,327,635 | hdr 0x60 | https://github.com/lutzroeder/netron/files/12022977/retinaface_1.trt.zip (1.05 MB zip, issue #725) | unstated (user upload) | unknown |
| yolov8n.engine | e1817058abc1f21db61cc086dd4ddabe405f7d91f3c48141693534ae9cf159bc | 4,706,808 | hdr 0x00, Ultralytics prefix | https://github.com/user-attachments/files/16322456/yolov8n.engine.zip (3.1 MB zip, issue #725) | model AGPL-3.0 per embedded metadata | Ultralytics 8.2.17 export, 2024-05-23 (from its JSON prefix) |

Copies (not committed) in
`/tmp/claude-1000/s/807194241304/scratchpad/tensorrt-samples/x/`.
Producing small controlled samples needs TensorRT + an NVIDIA GPU
(`trtexec --onnx=tiny.onnx --saveEngine=tiny.plan`), e.g. the
`nvcr.io/nvidia/tensorrt` container; NGC images are large and need a GPU
for building. Local `PKG/tests` has no TensorRT samples.

## Schema and family
- Schema: none (no official or unofficial schema for the plan body; timing cache likewise).
- Netron reader: yes (`source/tensorrt.js`), header/identification only; no graph, no tensors.
- Family (§4 catalog): none fits well - `none(magic+size header, opaque proprietary body)`. Closest template is `lazy/om` (magic header + opaque regions); the Ultralytics prefix is a "length-prefixed JSON header" (like `lazy/safetensors`, but u32 not u64).
- Netron's second matcher, "TensorRT FlatBuffers" (`tensorrt.Container`, l.122-145: u64 total length == file length at 0, then a FlatBuffers-like root/vtable check), suggests some TensorRT artifact is a FlatBuffer with an 8-byte size prefix; which artifact (timing cache? DLA loadable? TensorRT-RTX?) is not stated - unconfirmed.

## Identification
- Magic / signature: ASCII `ptrt` at engine start (E3 on 2 samples; Netron l.67). `ftrt` also accepted by Netron (no sample, unconfirmed; meaning unknown).
- Optional wrapper prefix (Ultralytics): u32 LE length L, `{` at +4, JSON of L chars, engine at 4+L (Netron l.55-57; Ultralytics engine.py l.497-499; checked on yolov8n.engine: L=1661, `ptrt` at 1665). Netron's gate is `byte[3]==0 && byte[4]=='{'`.
- Cheap structural checks (24-byte header, little-endian):
  - +0 `ptrt`; +4 u32 header version (0x00, 0x2B, 0x57, 0x59, 0x60, 0x61 known to Netron).
  - +8 u32 (0xD6 on 0x60 sample, 0xE8 on 0x00 sample; meaning unknown).
  - version 0x57-0x61: +12 u64 body size, +20 u32 (unknown, looks like a hash/checksum: 0x166CF9F6).
  - version 0x00/0x2B: +12 u32 (0 on sample), +16 u64 body size.
  - body size == extraction length - engine start - 24 held on both samples (E3, redundancy). Use it as the structural check and to bound the engine when it sits inside another file.
- Distinguish from: OM (`IMOD`/`PICO` magic), UFF (protobuf, no magic), safetensors (u64 length + `{` at 8, not u32 + `{` at 4), ONNX/protobuf files sharing extensions in `extensions.py`.
- Probe design: Rank.MAGIC on `ptrt` at 0 (or after the Ultralytics prefix) plus size check; `ftrt` as weaker MAGIC; extension `.engine/.plan/.trt` alone only as EXTENSION weak signal.

## File map
Only what the two samples and Netron show (rest of body opaque):
| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0 | 4 | ultralytics_meta_len (optional) | u32 LE | E3 (yolov8n) + Ultralytics source | no |
| 4 | L | ultralytics_meta (optional) | JSON | E3 | no |
| S (0, or 4+L) | 24 | plan_header | see Identification | E3 (size field) | no |
| S+24 | body size | plan_body | opaque, undocumented | E3 (extent) | no |

## Structures
not covered in breadth pass (header fields above; everything else unknown).

## Tensors
not covered in breadth pass. Weights are in the body unless the plan was
built with `kSTRIP_PLAN` / serialized with `kEXCLUDE_WEIGHTS` (official
docs); their location and layout are undocumented. The `nvinfer1::DataType` enum
in the public `NvInfer.h` bounds which dtypes may appear (not read in this
pass; the compatibility page mentions FP8 and FP4 engines).

## Graph
not covered in breadth pass. A built engine holds fused layers/kernels, not
the source network; the public way to list them is `IEngineInspector`
(runtime, needs GPU). No graph is expected to be recoverable statically.

## Provenance metadata
- Ultralytics prefix JSON: description, author, date, version, license, docs, stride, task, batch, imgsz, names (yolov8n sample).
- Inside the plan (official docs): TensorRT major/minor/patch/build and compute capability; location unknown.
- Torch-TensorRT wrapper: device, abi_target, hw_compatible, serialized_metadata, target_platform (Netron pytorch.js l.1843).

## Companion files and dependencies
- Weight-stripped plans: weights are resupplied at runtime from the identical ONNX model (`IParserRefitter::refitFromFile`) or the app; no weights file format.
- Version-compatible plans may embed a lean runtime (executable code); `kEXCLUDE_LEAN_RUNTIME` moves it to a separately shipped library.
- TensorRT-LLM: `config.json` + `rank<N>.engine` per rank (Companion-file set, unconfirmed).
- Triton: `<model>/<version>/model.plan` + `config.pbtxt` (protobuf text -> TASK-18.2 already covers that container).
- Containers needed: none new (zip, pickle, json, protobuf parsers exist). Embedded formats possible: plans "contain executable code" (official) - CUBIN/ELF/PTX inside the body is plausible but not seen in the first/last 4 KiB of either sample (searched for `\x7fELF`, `.version`, `.target`).

## Schemas
none.

## Inferences
- `ptrt` at engine start; body-size field at +12 (v0x57-0x61) or +16 (v0x00/0x2B) equals bytes remaining after the 24-byte header. E3 (exact match on 2 samples: 2,327,611 and 4,705,119). Counter-check: none failed.
- Ultralytics prefix length u32 LE at 0 locates `ptrt` at 4+L. E3 (1 sample + source).

## Open questions / next session
- Map header version (+4) and u32@+8 to TensorRT releases: needs differential builds with several TensorRT versions (docker `nvcr.io/nvidia/tensorrt`, needs NVIDIA GPU) - request toolchain on TASK-62 when Phase B starts.
- Is u32@+20 a checksum (try CRC32/xxhash over the body)?
- `ftrt` magic: which artifact (timing cache? weight-stripped plan? safe/DLA engine?)
- Netron "TensorRT FlatBuffers" container: which file is it?
- Timing-cache file layout: no sample, no source; produce one with `trtexec --timingCacheFile`.
- Search the full body for embedded ELF/CUBIN (`\x7fELF`, `.nv.info`) and PTX - Phase B entropy map.
- Ultralytics length is str length, not byte length: non-ASCII metadata would desync the prefix; parser should verify `ptrt` at 4+L and otherwise scan near it.
- Siblings without tasks: TensorRT-RTX engines, DLA loadables, Torch-TensorRT engine inside PyTorch archives (would be a child extraction from the pytorch parser), TensorRT-LLM engine dirs.

## Test vectors
retinaface_1.trt: `ptrt` @0, ver 0x60, body 2,327,611 @24. yolov8n.engine: JSON prefix 1661 @4, `ptrt` @1665, ver 0x00, body 4,705,119 @1689. Coverage beyond headers: 0%.

Priority note: Phase A: status=identified schema=none netron=yes samples=public blockers=undocumented-body,device-locked,toolchain:tensorrt+nvidia-gpu family=none(magic+size header, opaque proprietary body) effort=L
