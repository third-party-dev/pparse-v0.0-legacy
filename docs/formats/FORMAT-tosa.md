# FORMAT: tosa

Status: graph   Updated: 2026-12-17
(identify, tensors and graph parse on two flatc-built samples; v0 schema, `.json` form, file map and coverage are not done)
Blocked: none
Producer(s): Arm's TOSA serialization library (`tosa_serialization_lib`, C++ and Python), used by MLIR TOSA tooling and by Arm's reference model; `flatc --json` rendering for the JSON form        Extensions: `.tosa` (FlatBuffers), `.json` (the same graph as `flatc` JSON)        Beads: yannt-71z (Backlog: TASK-93)

Resolution: TOSA (Tensor Operator Set Architecture) files are a **FlatBuffers** serialization of a TOSA graph
(`file_identifier "TOSA"`, `file_extension "tosa"`, root `TosaGraph`). A `.json` text rendering of the same
schema also exists and Netron accepts it. It is not MLIR (FORMAT-mlir.md names TOSA only as a sibling: the
MLIR `tosa` dialect is a different, textual or bytecode representation of the same operator set). Found
missing by the Netron gap list (TASK-81).

Priority note: Phase A: status=researched schema=official netron=yes samples=none blockers=none family=FlatBuffers effort=S

## Sources
| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| https://raw.githubusercontent.com/meta-pytorch/tosa_serialization_lib-mirror/main/schema/tosa.fbs (accessed 2026-12-09; 8781 bytes, sha256 b99bbc00fab5...) | official (mirror of https://git.mlplatform.org/tosa/serialization_lib.git/) | `file_identifier "TOSA"` (l.19), `file_extension "tosa"` (l.21), `DType` (l.26), `ResizeMode`, `NanPropagationMode`, `Op` (l.56), `union Attribute` (l.136), ~80 `*Attribute` tables, `Version`, `TosaTensor`, `TosaOperator`, `TosaBasicBlock`, `TosaRegion`, `TosaGraph` (root, l.75 from the end) | Apache-2.0 (Arm Limited, 2020-2025). The GitHub mirror's last push is 2025-01-15 (repo description says it mirrors the mlplatform.org repo), so it may lag the upstream; upstream was not fetched |
| Netron `source/tosa.js` (406 lines), `source/tosa-schema.js` (2282 lines), `source/tosa-metadata.json` (local checkout 280e6cc7, accessed 2026-12-09) | RE (third-party reader) | detection (`tosa.js:6-16`: FlatBuffers identifier `TOSA`, or JSON with `regions` and `version._major`), version handling (l.24-82), graph construction (l.110-140+) | MIT. Registered `['.tosa', '.json']` with signature `/^....TOSA/` at `view.js:7346` |
| FORMAT-mlir.md, FORMAT-tflite.md (this repo) | internal | name TOSA only as a sibling | |

Netron reader: yes (`source/tosa.js`, `source/tosa-schema.js`, which holds **two** schemas, `v0` and `v1`).

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| schema v0 (`major == 0 && minor >= 80`, Netron's "0.80") | serialization lib for TOSA 0.80 | not diffed | none |
| schema v1 ("1.0", `major == 1`) | TOSA 1.0 | not diffed; the mirror schema read here is the current one (copyright 2020-2025) | none |

The version is the `Version` table at `TosaGraph.version` (required): `_major`, `_minor`, `_patch` (int32, default -1) and `_draft` (bool, default true). Netron reads it with a hand-written vtable walk to choose the schema, then decodes with that schema; other versions are rejected (`tosa.js:73-83`). Which schema the mirror file corresponds to, and what changed between v0 and v1, is unknown.

## Samples
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| tests/labs/tosa/select_2048x2048x3_i8.tosa | d23bd053ad7c... | 552 | 1.1.0 (draft) | `flatc -b` of select_2048x2048x3_i8.json | Apache-2.0 (Arm, example from the serialization_lib mirror) | `tests/labs/tosa/generate.sh`, flatc 23.5.26, schema = shipped `schema.fbs` |
| tests/labs/tosa/conv2d_256x256x3_f32.tosa | 9632b85b87f5... | 1048 | 1.1.0 (draft) | `flatc -b` of conv2d_256x256x3_f32.json | Apache-2.0 | same; two inline constants (100 and 12 bytes), Conv2dAttribute |

The mirror repo has JSON test examples (`python/pytests/examples/test_conv2d_256x256x3_f32.json`, 9022 bytes; `test_select_2048x2048x3_i8.json`, 2856 bytes; listed in the repo tree, not downloaded). Both example JSON files were downloaded (2026-12-17), kept in `tests/labs/tosa/` and rendered to binary with `flatc -b` (command in `generate.sh`). No third-party-produced `.tosa` has been seen: all samples are flatc renderings, so producer-specific quirks are untested.

## Schema and family
- Schema: official `.fbs`, Apache-2.0, **shipped** as `data/fbs/tosa/schema.fbs` (mirror copy, sha256 b99bbc00fab5..., header kept, `LICENSE.txt` beside it) with `schema.json` rendered by `build.sh`. Only this current (v1) schema is shipped; the v0.80 schema is not (open question).
- Netron reader: yes.
- Family (§4): FlatBuffers. Parser to copy: `lazy/flatbuffers` (tflite, mnn, rknn). The `Attribute` union has ~80 members; FORMAT-mslite.md noted the generic parser's union support needed testing with a union this large: **confirmed (E3)**, the unmodified generic parser decodes the `Attribute` union (Conv2dAttribute, SelectAttribute, ...) and `force_align` byte vectors on the samples. Implemented as a probe + options in `lazy/flatbuffers/__init__.py` (`TOSA_OPTIONS`, `tosa_version`) and `view/tosa.py`; no new parser package.

## Identification
- Magic / signature: FlatBuffers file identifier `TOSA` at bytes 4..8 (`tosa.fbs` l.19; Netron `/^....TOSA/`). **E3**: present at 4 in both samples, root offset 8 and 12.
- Cheap structural checks (<=4 KiB head): u32 root offset at 0 is within the file; `TOSA` at 4; root table's vtable is sane; `version` slot (id 0) present (it is `required`).
- Distinguish from: TFLite (`TFL3` at 4), Circle (`CIR0`), MSLite (`MSL2`), ESP-DL after its 16-byte header (no identifier).
- For the JSON form: a JSON object with a `regions` array and a `version` object with `_major`. Handled by identification on top of the JSON parser, not as a binary probe.
- Probe design (implemented, `lazy/flatbuffers.probe`): `TOSA` at 4 plus a readable `Version` table (`tosa_version`: root vtable slot 0 -> `Version` slots 0..2, int32 default -1) gives Rank.STRUCTURE with the version in the reason (`version 1.1.0`); the identifier alone with an unreadable version gives Rank.MAGIC. There is no extension-only rule (`.tosa` without the identifier is not claimed). The JSON form is not claimed (open).

## File map
A single FlatBuffers buffer rooted at `TosaGraph` (**E3** on both samples: root at 8/12, identifier at 4, schema walk consumes without errors). No `file_map()` or coverage figure has been implemented yet; the view does not report per-byte regions. Constant tensor payloads sit inline in `TosaTensor.data` (`[ubyte] (force_align: 8)`), so FlatBuffers vectors with 8-byte alignment inside the buffer. No framing or trailer known.

## Structures
From `tosa.fbs` (vtable id order; unconfirmed on bytes):

| Table | Fields |
| --- | --- |
| `TosaGraph` (root) | 0 version:Version (required), 1 regions:[TosaRegion] |
| `Version` | _major:int32=-1, _minor:int32=-1, _patch:int32=-1, _draft:bool=true |
| `TosaRegion` | name:string, blocks:[TosaBasicBlock] |
| `TosaBasicBlock` | name, operators:[TosaOperator], tensors:[TosaTensor], inputs:[string], outputs:[string] |
| `TosaOperator` | op:Op (uint32 enum), attribute:Attribute (union), inputs:[string], outputs:[string] |
| `TosaTensor` | name, shape:[int32], type:DType (uint32 enum), data:[ubyte] (force_align 8), variable:bool, is_unranked:bool, variable_name:string |

Operator attribute tables are one per op family (Conv2d, Pool, MatMul, Clamp, Rescale, Resize, CondIf, WhileLoop, Custom, ...). `CustomAttribute` carries `operator_name`, `domain_name`, `implementation_attrs:[ubyte]`.

## Tensors
- Metadata and data both live in `TosaBasicBlock.tensors`; a tensor with non-empty `data` is a constant (Netron's initializer test, `tosa.js:131-135`); `variable` marks stateful tensors.
- dtype (`DType`, uint32): UNKNOWN 0, BOOL, UINT8, INT4, INT8, INT16, INT32, INT48, FP32, UINT16, FP16, BF16, SHAPE, FP8E4M3, FP8E5M2 (`tosa.fbs` l.26-43; the file comment says new values go at the end). Registry mapping (decision-2): BOOL, U8, I4, I8, I16, I32, I48 (needs adding to the registry), F32, U16, F16, BF16, SHAPE (not a numeric dtype), F8E4M3, F8E5M2.
- Confirmed (E3, `conv` sample): `elements x dtype size == len(data)` for FP32 constants (5x5x4 = 100, 3x4 = 12). The view's `nbytes` returns `None` for INT4 (packing unknown), INT48, SHAPE and UNKNOWN; it does not guess.
- Shapes are int32 lists; `is_unranked` marks unranked tensors.

## Graph
- Hierarchy: `TosaGraph` -> `TosaRegion` -> `TosaBasicBlock` (a graph each in Netron, named `region/block`).
- Node: `TosaOperator.op` (`Op` enum, `tosa.fbs` l.56) plus union `attribute`.
- Edges: by **tensor name**: `inputs`/`outputs` string lists on operators and on the block; the name must resolve to a `TosaTensor` of the same block. **E3**: every name resolves on both samples; `Tosa.check_graph()` reports dangling names, inputs with no producer/constant/variable, and CondIf/While blocks not found. `Tosa.graph()` derives `producer -> tensor -> consumer` edges per block (key `blocks`, node ids are operator indices).
- Control flow: `CondIfAttribute{then_graph, else_graph}` and `WhileLoopAttribute{cond_graph, body_graph}` name other basic blocks by string; `YieldAttribute`; variables via `VariableAttribute`/`VariableWriteAttribute`/`VariableReadAttribute`.

## Provenance metadata
Only the `Version` table (major/minor/patch/draft). No producer string in the schema.

## Companion files and dependencies
None. JSON form needs the JSON parser (exists). No `pparse-cont:` task needed.

## Schemas
Shipped: `data/fbs/tosa/{schema.fbs,schema.json,build.sh,LICENSE.txt}` (mirror, accessed 2026-12-17; `build.sh` is `flatc --binary --schema` then the reflection JSON rendering). Not shipped: v0.80 (needs the upstream tag).

## Inferences
| Claim | Evidence | Counter-evidence checked |
| --- | --- | --- |
| A TOSA binary is FlatBuffers with identifier `TOSA` at byte 4 and root `TosaGraph`. | E5-from-source: schema (`file_identifier`) and Netron agree; no sample read. | none |
| The generic flatbuffers state machine parses TOSA with the shipped schema. | E3: two samples, all counts/offsets consistent, constant lengths equal dtype x shape, names resolve, audit + XML round trip + resume-at-every-byte pass. | only flatc-produced samples |
| Version selects between two incompatible schemas. | E1: Netron ships two (`tosa-schema.js` v0/v1) and chooses on `_major`/`_minor`. | the differences between them were not compared |

## Open questions / next session
- Done 2026-12-17: mirror schema shipped, samples built with flatc, probe + view + tests (`tests/unit/test_tosa_parser.py`, `-k tosa` in `test_load_order.py`).
- The upstream repo (git.mlplatform.org) was tried with curl and returned an empty body; still unchecked. Is the mirror current? Get the v0.80 schema and ship it; today a 0.80 file is parsed with the v1 schema (the probe reports its version but does not switch schemas), which may mis-decode.
- A `.tosa` produced by a real toolchain (MLIR tosa serialization, Arm Vela/ethos-u, torch TOSA backend) has not been seen.
- `file_map()` / coverage (`pparse-regions`) are not implemented.
- INT4/INT48 and SHAPE tensor data layouts.
- `.json` rendering: identify (`regions` array + `version._major`) on top of the JSON parser; not done.
- A `pparse tosa` summary/graph subcommand beyond the generated `view` (the view exposes `tensors` and `graph`).

## Test vectors
| Sample | Version | Blocks | Operators | Tensors | Constants |
| --- | --- | --- | --- | --- | --- |
| select_2048x2048x3_i8.tosa | 1.1.0 | 1 (`main/main`) | 1 (SELECT) | 4 | 0 |
| conv2d_256x256x3_f32.tosa | 1.1.0 | 1 (`main/main`) | 3 (CONST, CONST, CONV2D) | 6 (2 consts, input, 2 zero points, result) | 2 (100 B, 12 B) |

Coverage %: not measured.
