# FORMAT: tosa

Status: researched   Updated: 2026-12-09
(researched = from sources only, nothing confirmed on bytes; no sample was read)
Blocked: none
Producer(s): Arm's TOSA serialization library (`tosa_serialization_lib`, C++ and Python), used by MLIR TOSA tooling and by Arm's reference model; `flatc --json` rendering for the JSON form        Extensions: `.tosa` (FlatBuffers), `.json` (the same graph as `flatc` JSON)        Backlog: TASK-93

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
| none local; none located | | | | | | |

The mirror repo has JSON test examples (`python/pytests/examples/test_conv2d_256x256x3_f32.json`, 9022 bytes; `test_select_2048x2048x3_i8.json`, 2856 bytes; listed in the repo tree, not downloaded). They are the JSON rendering, usable with `flatc -b tosa.fbs file.json` to make tiny binary samples (flatc not run in this pass).

## Schema and family
- Schema: official `.fbs`, Apache-2.0, shippable under `data/fbs/tosa/` with the header kept, one directory per schema version (v0 and v1) if both are wanted; render `schema.json` with the `data/fbs/README.md` recipe. The upstream repo (mlplatform.org) should be fetched for the v0.80 tag before shipping.
- Netron reader: yes.
- Family (§4): FlatBuffers. Parser to copy: `lazy/flatbuffers` (tflite, mnn, rknn). The `Attribute` union has ~80 members; FORMAT-mslite.md noted the generic parser's union support needs testing with a union this large (`lazy/flatbuffers/state.py` near l.186-246).

## Identification
- Magic / signature (from source): FlatBuffers file identifier `TOSA` at bytes 4..8 (`tosa.fbs` l.19; Netron `/^....TOSA/`).
- Cheap structural checks (<=4 KiB head): u32 root offset at 0 is within the file; `TOSA` at 4; root table's vtable is sane; `version` slot (id 0) present (it is `required`).
- Distinguish from: TFLite (`TFL3` at 4), Circle (`CIR0`), MSLite (`MSL2`), ESP-DL after its 16-byte header (no identifier).
- For the JSON form: a JSON object with a `regions` array and a `version` object with `_major`. Handled by identification on top of the JSON parser, not as a binary probe.
- Probe design: Rank.STRUCTURE for `TOSA` at 4 plus root/vtable plausibility; the JSON form a separate, lower-confidence claim.

## File map
Source-stated only: a single FlatBuffers buffer rooted at `TosaGraph`. Constant tensor payloads sit inline in `TosaTensor.data` (`[ubyte] (force_align: 8)`), so FlatBuffers vectors with 8-byte alignment inside the buffer. No framing or trailer known.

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
- INT4 packing and INT48 byte width are not stated in the schema: open question.
- Shapes are int32 lists; `is_unranked` marks unranked tensors.

## Graph
- Hierarchy: `TosaGraph` -> `TosaRegion` -> `TosaBasicBlock` (a graph each in Netron, named `region/block`).
- Node: `TosaOperator.op` (`Op` enum, `tosa.fbs` l.56) plus union `attribute`.
- Edges: by **tensor name**: `inputs`/`outputs` string lists on operators and on the block; the name must resolve to a `TosaTensor` of the same block (to verify).
- Control flow: `CondIfAttribute{then_graph, else_graph}` and `WhileLoopAttribute{cond_graph, body_graph}` name other basic blocks by string; `YieldAttribute`; variables via `VariableAttribute`/`VariableWriteAttribute`/`VariableReadAttribute`.

## Provenance metadata
Only the `Version` table (major/minor/patch/draft). No producer string in the schema.

## Companion files and dependencies
None. JSON form needs the JSON parser (exists). No `pparse-cont:` task needed.

## Schemas
Not shipped in this pass. Proposed: `data/fbs/tosa/v1/tosa.fbs` from the mlplatform.org tag matching TOSA 1.0, and `v0/` for 0.80, each with a rendered `schema.json`.

## Inferences
| Claim | Evidence | Counter-evidence checked |
| --- | --- | --- |
| A TOSA binary is FlatBuffers with identifier `TOSA` at byte 4 and root `TosaGraph`. | E5-from-source: schema (`file_identifier`) and Netron agree; no sample read. | none |
| Version selects between two incompatible schemas. | E1: Netron ships two (`tosa-schema.js` v0/v1) and chooses on `_major`/`_minor`. | the differences between them were not compared |

## Open questions / next session
- Fetch the upstream repo (git.mlplatform.org) and its tags: is the mirror current? Get the v0.80 schema.
- Build a tiny `.tosa` with `flatc -b` from the example JSON; confirm `TOSA` at 4 and the version table.
- Does `lazy/flatbuffers` cope with an 80-member union and `force_align` vectors?
- INT4/INT48 and SHAPE tensor data layouts.
- `.json` extension clash: the TOSA JSON form shares `.json` with every other JSON format; define the identification rule.
- Who writes `.tosa` files in practice (MLIR `tosa` serialization pass, Arm ethos-u / vela flow, torch TOSA backend)?

## Test vectors
None (no sample).
