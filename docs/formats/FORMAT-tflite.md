# FORMAT: tflite

Status: identified   Updated: 2026-12-04
(identified = sources plus a head/tail fingerprint check on one local sample, see Inferences; nothing else confirmed on bytes)
Blocked: none
Producer(s): TensorFlow Lite converter (`tf.lite.TFLiteConverter`, `tflite_convert`), LiteRT (Google's rename of TFLite) tooling incl. `ai-edge-torch` (PyTorch to tflite), Keras export, `tf2onnx`-inverse tools, Ultralytics `export(format="tflite")` (probable producer of the local sample, unconfirmed), MediaPipe/TFLite Support metadata writers, `flatc` + `schema.fbs`        Extensions: .tflite (also .lite, .tfl per Netron)        Backlog: TASK-77

Resolution: TFLite is a real, distinct format (not a placeholder). pparse already has
a parser: `lazy/flatbuffers` (probe `head[4:8] == b"TFL3"`, `lazy/flatbuffers/__init__.py:224-225`) +
a bundled schema (`data/fbs/tflite/schema.fbs` + rendered `schema.json`) + a hand-written
view `view/tflite.py`. This document records what the sources say beyond that parser (see
"What this doc adds beyond the existing parser"). The `tflite` entry in `ident/extensions.py:764-778`
copies Netron's extension list (`.tflite .lite .tfl .bin .pb .tmfile .h5 .model .json .txt .dat .nb .ckpt .onnx`,
Netron `view.js:7283`); most of those extensions belong to other formats (Tengine `.tmfile`, ONNX, PaddleLite `.nb`...)
and must not be treated as TFLite signals; only the `TFL3` identifier at bytes 4-7 is a strong signal.
Siblings with their own docs: [circle](FORMAT-circle.md) (Samsung fork of the same schema,
identifier `CIR0`) and [mediapipe](FORMAT-mediapipe.md) (`.task` zip bundles of tflite + TFLite Metadata `M001`
convention).

## Sources
| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| https://raw.githubusercontent.com/tensorflow/tensorflow/master/tensorflow/compiler/mlir/lite/schema/schema.fbs (accessed 2026-12-04; 48,042 bytes; sha256 daaef02b...0129; last commit touching the file 5442ef59..., 2026-09-24 per GitHub API) | official | the schema (canonical copy now lives under `compiler/mlir/lite/schema/`; the former path `tensorflow/lite/schema/schema.fbs` returns 404 on master, `tensorflow/lite/schema/schema_generated.h` just forwards to `tensorflow/compiler/mlir/lite/schema/schema_generated.h`). `file_identifier "TFL3"` (l.33), `file_extension "tflite"` (l.35), `root_type Model` (l.1792), revision history (l.15-28), `TensorType` (l.41-68), `Tensor` (l.293), `BuiltinOperator` (l.346-565), `Operator` (l.1615), `SubGraph` (l.1665), `Buffer` (l.1690), `ExternalBuffer` (l.1707), `Model` (l.1753) | line numbers from the local copy in the scratchpad. Apache-2.0 header (l.1-13), Copyright 2017 The TensorFlow Authors |
| https://raw.githubusercontent.com/tensorflow/tensorflow/master/tensorflow/lite/schema/BUILD (accessed 2026-12-04) | official | shows the archived schema versions `schema_v0.fbs`..`schema_v3.fbs` under `compiler/mlir/lite/schema` (l.69-72) used by `upgrade_schema.py` | only the BUILD file read; `upgrade_schema.py` (12,850 bytes) not read |
| `PKG/src/thirdparty/pparse/data/fbs/tflite/schema.fbs` (local, sha256 cf3a0e48...9d23, 33,300 bytes) and `schema.json` (114,828 bytes) | official (an older copy of the upstream file) | the schema pparse ships today: stops at revision "3b", `TensorType` through `INT4 = 17`, `BuiltinOperator` through `RIGHT_SHIFT = 161`, no `Buffer.offset/size` | see "Schema and family" for the gap |
| Netron `source/tflite.js`, `source/tflite-schema.js`, `source/tflite-metadata.json` (local checkout dd82f5d, accessed 2026-12-04) | RE (third-party reader, schema generated from the upstream `.fbs`, current: includes INT2/UINT4/FLOAT8, `external_buffer`, `MultiAxisQuantization`) | detection (`tflite.js:8-27`), graph/tensor construction, signature display, `Buffer.offset/size` external reading (`tflite.js:114-118`, `tflite.js:456-460`), trailing zip attachments (`tflite.js:54-65`), `TFLITE_METADATA`/`min_runtime_version` metadata (`tflite.js:108-158`) | Netron MIT (Lutz Roeder). Registered at `view.js:7283` for `.tflite .lite .tfl .bin .pb .tmfile .h5 .model .json .txt .dat .nb .ckpt .onnx` with content regex `/^....TFL3/`. Netron does **not** read `ExternalBuffer`/`external_buffers` data (schema classes exist, `tflite-schema.js:277`, `:3414`; no use in `tflite.js`) |
| `PKG/docs/notes/tflite-notes.md`, `PKG/docs/notes/flatbuffer-notes.md`, `PKG/src/thirdparty/pparse/lazy/flatbuffers/`, `PKG/src/thirdparty/pparse/view/tflite.py` (read, allowed for this format) | internal | how pparse parses TFLite today; `flatc --json` recipe | see "What this doc adds" |
| `PKG/docs/formats/FORMAT-circle.md`, `FORMAT-mediapipe.md` | internal | sibling schemas/wrappers | linked, not duplicated |

Netron reader: yes (`source/tflite.js`, `source/tflite-schema.js`, `source/tflite-metadata.json`).

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| `Model.version:uint` (root table slot 4) carries the schema version; the file identifier `TFL3` "corresponds to" version 3 (`schema.fbs` l.32-33; revision history l.15-28). Netron's fallback accepts a `.tflite` with an empty identifier if `Model.version == 3` (`tflite.js:15-20`) | revision history: 0 initial; 1 subgraphs; 2 NN API op names; 3 buffer data moved from `Tensor` to `Model.buffers`; 3a new `builtin_code` field; 3b `SignatureDef` fields renamed; **3c** constant tensor and custom-op buffers may live outside the FlatBuffer (`Buffer.offset/size`, `Operator.large_custom_options_*`; the `Model > 2 GB` case); **3d** `ExternalBuffer`/`ExternalBufferGroup` tables and `Tensor.external_buffer` for "immutable data stored in external files" (l.24-28) | enum values only ever appended ("All new members ... must be added at the end", l.37-38). `TensorType`: INT4=17, BFLOAT16=18, INT2=19, UINT4=20, FLOAT8_E4M3FN=21, FLOAT8_E5M2=22 on master | local: version 3 (see Inferences) |

Which TF/LiteRT release introduced each TensorType/op/field is not stated in the schema file and was not researched: open question. The converter's `min_runtime_version` metadata entry (a buffer with a string, e.g. present in the local sample) tells which runtime is required (`tflite.js:123-126`; entry name seen in the local sample head).

## Samples
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| `tests/data/models/yolo/yolov5su_float32.tflite` (local) | not computed (whole file not read) | 36,832,425 | TFL3, `Model.version` 3, FLOAT32 | local | unknown (Ultralytics export; AGPL-3.0 for Ultralytics weights is likely, unconfirmed) | probably `YOLO(...).export(format="tflite")`; metadata entries `CONVERSION_METADATA`, `min_runtime_version`; has a **deflate-compressed appended zip with one member `metadata.json`** (2,166 bytes uncompressed) |
| `mediapipe/util/tflite/testdata/test_model.tflite` (public; see FORMAT-mediapipe.md) | 8dadb61d...362d | 416 | TFL3 | MediaPipe repo | Apache-2.0 | repo test data (tiny) |
| `blaze_face_short_range.tflite` (public; see FORMAT-mediapipe.md) | head only | 229,746 | TFL3 + `M001` metadata | storage.googleapis.com/mediapipe-models | per model card | Google |

- Small samples can be generated license-clean with `flatc -b` from a hand-written JSON `Model` against the upstream `schema.fbs`, or with the TFLite converter on a tiny Keras model.

## Schema and family
- Schema: official, FlatBuffers `.fbs`, Apache-2.0 (header l.1-13), shippable (already shipped under `data/fbs/tflite/`; **stale**, see below).
- Netron reader: yes (`source/tflite.js`).
- Family (§4 catalog): FlatBuffers (file identifier at offset 4). Existing parser to copy/extend: `lazy/flatbuffers` + `view/tflite.py`.

## Identification
- Magic / signature: FlatBuffers file identifier `TFL3` at bytes 4-7 (schema l.33; Netron `tflite.js:12`, `view.js:7283` regex `/^....TFL3/`). **Confirmed on the local sample** (`1c 00 00 00 54 46 4c 33`, E2, see Inferences).
- Cheap structural checks (<=4 KiB head): u32 LE root offset at 0 (28 in the sample) with 8 <= root < file size; soffset at root to a vtable; `Model` vtable slots: version 4, operator_codes 6, subgraphs 8, description 10, buffers 12, metadata_buffer 14, metadata 16, signature_defs 18, external_buffer_groups 20, external_buffers 22 (derived from the `Model` field order, `schema.fbs` l.1753-1790; slots 20/22 only on current schema). Tail check: the appended zip, see "File map".
- Distinguish from: Circle (`CIR0`, [FORMAT-circle.md](FORMAT-circle.md)); MNN/RKNN/ArmNN flatbuffers (no or different identifier; the existing probe uses `.mnn` extension + plausible root offset); the nested TFLite Metadata flatbuffer (`M001`, a different schema, see [FORMAT-mediapipe.md](FORMAT-mediapipe.md)); zip files that contain a `.tflite` (MediaPipe `.task`, `PK` at 0).
- Probe design (today): Rank.STRUCTURE on `TFL3` at 4, Rank.EXTENSION on `.tflite` alone (`lazy/flatbuffers/__init__.py:224-227`). Gaps: `.lite`/`.tfl` are not probed, `TFLITE_OPTIONS["ext_list"]` is `[".tflite"]` only (`__init__.py:214-218`); a model with a missing identifier but `Model.version == 3` (Netron's `.tflite` fallback, `tflite.js:15-20`) is claimed only by extension.

## File map
Region table is not covered in the breadth pass beyond the following source-stated outline (FlatBuffers is not footer-indexed; tables, vectors and strings are reached through offsets):

| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0 | 4 | root table offset (u32 LE) | flatbuffers | E2 on local sample (value 28) | yes |
| 4 | 4 | file identifier `TFL3` | ASCII | E2 | yes (probe) |
| 8.. | variable | vtables, tables, vectors, strings, inline `Buffer.data` (16-byte `force_align`, `schema.fbs` l.1691) | flatbuffers | schema | yes (schema-driven) |
| `Buffer.offset` | `Buffer.size` | external buffer data "outside of flatbuffers", offset relative to the beginning of the file, "only valid if > 1" (l.1688-1699; Netron tests `!== 0n`, `tflite.js:114,456`) | raw bytes | schema + Netron, unconfirmed on bytes | **no**: bundled schema lacks these fields |
| `Operator.large_custom_options_offset` | `..._size` | custom-op options outside flatbuffers (l.1647-1652, same convention) | raw bytes | schema, unconfirmed | no |
| `ExternalBuffer.offset` | `ExternalBuffer.length` | slice of an **external file** named by its `ExternalBufferGroup.name` (l.1702-1714); `packing:string` unspecified | raw bytes in a companion file | schema only | no |
| end of file (in a zip EOCD found within the last ~64 KiB) | to EOF | optional **appended zip** ("associated files": labels, `metadata.json`, ...) with file-absolute member offsets | `embedded:zip` | E2 on local sample (EOCD at file offset 36,832,403, 1 entry, central dir offset 36,832,344 = absolute; method 8) ; Netron `tflite.js:54-65`; MediaPipe `metadata_extractor.cc` / `zip_utils.cc` (see FORMAT-mediapipe.md) | no (`lazy/zip` exists; not wired to tflite) |

The appended zip is the TFLite Metadata "associated files" convention: the MediaPipe populator appends zip members to the tflite buffer and the extractor opens the whole buffer as a zip, tolerating failure (FORMAT-mediapipe.md Sources). MediaPipe's reader requires stored (uncompressed) members (`zip_utils.cc:60-75`, via FORMAT-mediapipe.md); the local sample's member is deflated, so real writers differ.

## Structures
Source-stated, unconfirmed on bytes (from `schema.fbs`, master):
- `Model` (root): `version:uint`, `operator_codes:[OperatorCode]`, `subgraphs:[SubGraph]` (0th is main), `description:string`, `buffers:[Buffer]` (0th must be an empty sentinel), `metadata_buffer:[int]` (deprecated), `metadata:[Metadata{name, buffer}]`, `signature_defs:[SignatureDef]`, `external_buffer_groups:[ExternalBufferGroup]`, `external_buffers:[ExternalBuffer]` (l.1753-1790).
- `SubGraph`: `tensors`, `inputs`, `outputs` (tensor indices), `operators` (execution order), `name`, `debug_metadata_index` (l.1665-1688).
- `Tensor`: `shape:[int]`, `type:TensorType`, `buffer:uint`, `name`, `quantization`, `is_variable`, `sparsity`, `shape_signature:[int]` (-1 = unknown dim), `has_rank`, `variant_tensors:[VariantSubType]`, `external_buffer:uint` (l.293-343; Netron slot 24 for `external_buffer`, `tflite-schema.js:277`).
- `Operator`: `opcode_index`, `inputs`/`outputs` (-1 = absent optional input), `builtin_options` (union), `custom_options:[ubyte]` + `custom_options_format` (FLEXBUFFERS), `mutating_variable_inputs`, `intermediates`, `large_custom_options_offset/size`, `builtin_options_2` (second union, because of the Java 128-member union limit), `debug_metadata_index` (l.1615-1662).
- `OperatorCode`: `deprecated_builtin_code:byte`, `custom_code`, `version:int=1`, `builtin_code:int32`; use `builtin_code` when the byte field equals `PLACEHOLDER_FOR_GREATER_OP_CODES` (127) (l.1578-1594; `BuiltinOperator` l.480).
- `SignatureDef`: `inputs`/`outputs:[TensorMap{name, tensor_index}]`, `signature_key`, `subgraph_index` (l.1726-1751).
- `SparsityParameters` (TACO-like `traversal_order`, `block_map`, `dim_metadata` with `DENSE`/`SPARSE_CSR`, l.176-283), `QuantizationParameters` (see Tensors).

## Tensors
- Where metadata lives: `SubGraph.tensors[i]` (name, shape, `shape_signature`, `type`, `quantization`, `sparsity`, `is_variable`). Layout is row-major with operator-defined meaning ("builtin ops use [batch, height, width, channels]" i.e. NHWC; index `[i,j,k]` of shape `[4,3,2]` maps to `data_buffer[i*3*2 + j*2 + k]`, l.293-309).
- Where data lives: `Model.buffers[Tensor.buffer]` (0 = no data: activations, graph inputs/outputs); inline `Buffer.data` (16-byte aligned), or file-absolute `Buffer.offset/size` (3c), or an `ExternalBuffer` in another file (3d, `Tensor.external_buffer != 0`; 0 means the embedded `buffer` is used, l.334-340). Little-endian target assumed ("opaque container with the assumption that the target device is little-endian", l.303-305). String tensors: int32 count, int32 offset table, UTF-8 payloads (Netron `tflite.js:466-495`, unconfirmed against a schema statement).
- Quantization (`QuantizationParameters`, l.158-): affine `f = scale * (q - zero_point)` with `scale:[float]`, `zero_point:[long]` (length 1 = per tensor, N = per channel), `quantized_dimension:int`, `min`/`max` (informational), and `details:QuantizationDetails` union (`CustomQuantization`, `BlockwiseQuantization{scales, zero_points, block_size, block_shape}` where scales/zero_points are **tensor indices** into the same subgraph, `MultiAxisQuantization{scales, zero_points, block_size, quantized_dimensions}` superseded by Blockwise; when `details` is not NONE the other fields are ignored) (l.77-157, 158-175). Blockwise `block_shape` is marked "not supported yet" in the schema (l.98). Netron only reads the linear fields (`tflite.js:430-441`).
- Sparsity: `SparsityParameters` per tensor, with the dense shape recorded in `shape`; the stored data is the compressed traversal (l.176-283, not studied).
- **dtype mapping (`TensorType : byte`, l.41-68) to decision-2 registry names**, all ids >= 0 (no negative ids, unlike Circle):

  | id | TFLite name | registry candidate | note |
  | --- | --- | --- | --- |
  | 0 | FLOAT32 | F32 | default when `type` is absent (field default 0; `view/tflite.py:57` also defaults to 0) |
  | 1 | FLOAT16 | F16 | |
  | 2 | INT32 | I32 | |
  | 3 | UINT8 | U8 (+quant) | |
  | 4 | INT64 | I64 | |
  | 5 | STRING | no fixed width | string-tensor layout above |
  | 6 | BOOL | BOOL | 1 byte per element assumed (unconfirmed) |
  | 7 | INT16 | I16 | |
  | 8 | COMPLEX64 | C64 (registry entry unknown) | |
  | 9 | INT8 | I8 (+quant) | |
  | 10 | FLOAT64 | F64 | |
  | 11 | COMPLEX128 | C128 (registry entry unknown) | |
  | 12 | UINT64 | U64 | |
  | 13 | RESOURCE | opaque | "experimental", l.50-52 |
  | 14 | VARIANT | opaque; nested type in `variant_tensors` | experimental |
  | 15 | UINT32 | U32 | |
  | 16 | UINT16 | U16 | |
  | 17 | INT4 | I4 | **sub-byte**; packing (two per byte, nibble order) is not stated in the schema: open question |
  | 18 | BFLOAT16 | BF16 | |
  | 19 | INT2 | I2 | **sub-byte** (four per byte?), unstated |
  | 20 | UINT4 | U4 | sub-byte |
  | 21 | FLOAT8_E4M3FN | F8_E4M3FN (the "FN" = finite, no inf variant) | Netron names it `float8e4m3fn` (`tflite.js:519`) |
  | 22 | FLOAT8_E5M2 | F8_E5M2 | Netron `float8e5m2` (`tflite.js:520`) |

  Netron lower-cases the enum name, special-casing BOOL (`boolean`), COMPLEX64/128 (`complex<float32/64>`), and the two FLOAT8 types (`tflite.js:516-520`).
- Existing view gap: `view/tflite.py` maps only ids 0, 2, 3, 4, 7, 9, 10, 12, 15, 16 (`TF_TO_ST_TYPE`, l.36-47); FLOAT16 (1), BOOL (6), STRING (5), COMPLEX, INT4 and later ids raise `KeyError` in `get_type()`. The dtype registry needs a sub-byte story (INT2/INT4/UINT4 not byte-addressable) and the FP8 pair; byte length for sub-byte types = ceil(elements * bits / 8) is the natural rule but is not stated by the schema.
- Compare Circle ([FORMAT-circle.md](FORMAT-circle.md)): Circle's `TensorType` shares 0-18 and has different ids beyond (negative `UINT4 = -1`, GGML, MX); the **same numeric id means different dtypes in TFLite (UINT4 = 20) and Circle**, so the dtype tables must be per-format.

## Graph
- Shape: `Model.subgraphs` is a **list** of subgraphs; index 0 is the main/primary graph (l.1762-1764). A subgraph is `tensors` + `inputs`/`outputs` (tensor-index lists) + `operators` (a topologically ordered list: "All operators, in execution order", l.1678). Edges are tensor indices: an `Operator.inputs/outputs` entry indexes `SubGraph.tensors` of the **same subgraph** (-1 = omitted optional input). Constants are tensors with a non-empty buffer (Netron `tflite.js:208`).
- Node record: `opcode_index` -> `Model.operator_codes[i]` -> `BuiltinOperator` (int32, range ADD = 0 to STABLEHLO_CASE = 209 on master, l.346-565; id 127 `PLACEHOLDER_FOR_GREATER_OP_CODES`, ids below 127 also fit the legacy byte field) or `CUSTOM` (32) with `custom_code` string; attributes come from the typed `builtin_options` union (`BuiltinOptions`, l.569-) or the second `builtin_options_2` union (l.701-), or FlexBuffers `custom_options`. `DELEGATE` (51) is a placeholder for ops handled by another backend (l.401-404). Op-name display metadata: Netron's `tflite-metadata.json`.
- **Control flow and subgraph references (input to the Graph view)**: subgraph references are plain integers in the op's options, not names:
  | Op (id) | Options table (field(s) -> subgraph index) | Meaning |
  | --- | --- | --- |
  | CALL (31) | `CallOptions.subgraph:uint` (l.1144-1147) | invoke another subgraph with this op's inputs/outputs |
  | IF (118) | `IfOptions.then_subgraph_index`, `else_subgraph_index` (l.1436-1439) | first input is the condition; branches are subgraphs |
  | WHILE (119) | `WhileOptions.cond_subgraph_index`, `body_subgraph_index` (l.1445-1448) | loop; cond and body are subgraphs |
  | CALL_ONCE (129) | `CallOnceOptions.init_subgraph_index` (l.1441-1443) | run an initialisation subgraph once (stateful init, e.g. variable/hash-table setup) |
  | STABLEHLO_WHILE (200), STABLEHLO_CASE (209), STABLEHLO_COMPOSITE (206) | `StablehloWhileOptions.cond_/body_subgraph_index` (l.763-766), `StablehloCaseOptions.branch_subgraph_indices:[int]` (l.869-871), `StableHLOCompositeOptions.decomposition_subgraph_index` (l.1600-1606) | StableHLO control flow / composites; the schema marks several StableHLO ops "No runtime support" (l.555, 561) |
  Semantics of the operand layout of IF/WHILE (which inputs map to which subgraph inputs) is **not stated in the schema** and was not researched: open question. For the Graph view this means: the graph is a forest of subgraphs linked by index-bearing ops, so a `Graph` model needs (a) a per-subgraph node list and (b) "subgraph reference" edges from the calling node, found by option type, not by tensor edges. Tensor indices are per-subgraph (a tensor index in subgraph 2 is unrelated to the same number in subgraph 0).
- Signatures: `Model.signature_defs[]` map `signature_key` + named inputs/outputs (`TensorMap{name, tensor_index}`) onto a subgraph (`subgraph_index`) (l.1726-1751); Netron groups signatures by subgraph (`tflite.js:166`). Signature entry points are how multi-entry models (e.g. `serving_default`, `train`, `infer`) expose their graphs.
- Graph inputs/outputs: `SubGraph.inputs/outputs`. Names from `Tensor.name`.

## Provenance metadata
- `Model.description:string` (e.g. converter text); `Model.metadata:[Metadata{name, buffer}]` with entries seen in the sample: `CONVERSION_METADATA` (a buffer holding a small flatbuffer from `conversion_metadata.fbs`, defined next to the schema in `tensorflow/lite/schema/`; not read) and `min_runtime_version` (a string buffer; Netron `tflite.js:123-126`). `TFLITE_METADATA` (identifier `M001`) holds the TFLite Support metadata flatbuffer: author, license, per-input/output descriptions, associated files (Netron `tflite.js:128-150`; schema in [FORMAT-mediapipe.md](FORMAT-mediapipe.md)). `SubGraph.name`, `Tensor.name`.
- Appended zip members (e.g. Ultralytics `metadata.json`, label files) are provenance too (see File map).

## Companion files and dependencies
- Weights are normally inline. External weights: `Buffer.offset/size` in the same file (> 2 GB models) and, in schema revision 3d, `ExternalBuffer` entries referring to separate files by `ExternalBufferGroup.name` (name/URI semantics unspecified).
- Embedded: appended zip (`lazy/zip` incl. zip64 exists, no new container type; EOCD must be located from the end of file and member offsets are file-absolute), nested `TFLITE_METADATA` flatbuffer (`M001`, needs a second schema), FlexBuffers `custom_options` (a separate encoding; no pparse parser exists, but FlexBuffers is a self-describing binary format; it would be a `pparse-cont:` candidate if op attributes of custom/flex ops are wanted, not created: not a container).
- Wrapped by: MediaPipe `.task` zip bundles (see FORMAT-mediapipe.md), Samsung `nnpackage` (Circle variants).
- No missing container types for core TFLite: FlatBuffers and zip parsers exist. No pparse-cont task is needed.

## Schemas
Shipped: `data/fbs/tflite/schema.fbs` + `schema.json` (stale, see above). Plan: refresh `schema.fbs` from the upstream master path (`tensorflow/compiler/mlir/lite/schema/schema.fbs`), pin to a TF commit/tag, keep the Apache-2.0 header, regenerate `schema.json` (`data/fbs/README.md`). Check the JSON-schema path copes with: `ulong`, a second union (`BuiltinOptions2`), `QuantizationDetails` union, `[long]`, `[bool]` vectors, `force_align`, and enum values > 127 in `BuiltinOperator : int32`. Keep an older-schema copy so that old files (no `external_buffer`...) still parse (FlatBuffers is forward and backward compatible by construction; unknown fields are ignored).

## What this doc adds beyond the existing parser
The existing parser (`lazy/flatbuffers` + `view/tflite.py`) already does: probe by `TFL3`/`.tflite`, schema-driven lazy walk with the bundled schema, a flat name->tensor dict for **subgraph 0 only** (`_after_load`, `view/tflite.py:110-116`) with `as_numpy` for ten dtypes. This FORMAT doc adds:
1. **Schema staleness**: the bundled schema (revision 3b) lacks 3c/3d: `Buffer.offset/size` (so >2 GB models and external data read as empty), `Operator.large_custom_options_*`, `builtin_options_2`, `Tensor.external_buffer`, `Model.external_buffers`, `BlockwiseQuantization`/`MultiAxisQuantization`, StableHLO ops, ops 162-209, and tensor types 18-22 (BFLOAT16, INT2, UINT4, FLOAT8_E4M3FN, FLOAT8_E5M2). Where the data is absent, FlatBuffers reads silently as default (0 / empty), so wrong results rather than errors are likely.
2. **dtype registry input** (decision-2): the full `TensorType` table above incl. sub-byte INT4/UINT4/INT2, BF16 and the two FP8 variants, plus the observation that the view's map covers 10 of 23 ids and raises `KeyError` on FLOAT16/BOOL/STRING.
3. **Graph shape** (decision-3): multiple subgraphs, per-subgraph tensor index spaces, subgraph references via integer fields in IF/WHILE/CALL/CALL_ONCE (and StableHLO) options, signature_defs as entry points, the current view only exposes subgraph 0.
4. **Appended zip** (E2 on the local sample): a trailing deflate zip with file-absolute member offsets; the parser currently treats those bytes as unparsed tail.
5. **Metadata taxonomy**: `CONVERSION_METADATA`, `min_runtime_version`, `TFLITE_METADATA` (`M001`), and where each is reached (`Model.metadata` -> `buffers`).
6. Identification gaps (`.lite`/`.tfl`, missing identifier with `version == 3`, non-TFLite extensions inherited from Netron's list).
7. Latent bugs in `view/tflite.py` (not fixed here): `STTYPE_NP_MAP` is referenced but not defined on the class (`as_numpy`, l.82), `res.reshape(...)` result is discarded (l.83), tensors are keyed by name (duplicates overwrite).

## Inferences
- **Fingerprint check on `tests/data/models/yolo/yolov5su_float32.tflite` (first and last 4 KiB only), 2026-12-04**:
  - E2 (consistent with the schema, predictions held): bytes 0-7 = `1c 00 00 00 54 46 4c 33` (root offset 28, identifier `TFL3`). Vtable at 8 (size 20, table size 32) with slots in the order of the `Model` field list: version (slot 4) offset 0x1c, operator_codes 0x18, subgraphs 0x14, description 0x10, buffers 0x0c, metadata_buffer absent (0), metadata 0x08, signature_defs 0x04, and no external_buffer_* slots (older writer). `Model.version` read at 56: 3.
  - E2: `Model.metadata` holds two named entries visible in the head: `CONVERSION_METADATA` and `min_runtime_version`.
  - E2: tail contains a zip EOCD (`PK\x05\x06`, 1 entry, central directory size 59 at file offset 36,832,344 = the value stored in the EOCD, i.e. file-absolute), one central-directory entry `metadata.json`, method 8 (deflate), compressed 889 / uncompressed 2,166, local header offset 36,831,412 (file-absolute). Counter-evidence checked: the zip is appended to, not wrapping, the flatbuffer (root offset and identifier are at 0-7).
  - Not checked: sha256 (whole file not read), subgraph/tensor counts, whether a Buffer uses `offset/size`.

## Open questions / next session
- Refresh the shipped schema from upstream master and check the JSON-schema renderer and the lazy walker on unions, `ulong`, int32 enums, 2 unions, `force_align` (see Schemas). Decide whether to keep older schema copies.
- Sub-byte packing of INT4/UINT4/INT2 (nibble order, rows padded?), BOOL width, FP8 encodings in buffers (not in the schema; look at TFLite kernels/`tensor_utils` or converter code: not read).
- Operand layout of IF/WHILE/CALL_ONCE to subgraph inputs/outputs (runtime docs or kernels `if.cc`/`while.cc`: not read), how `STABLEHLO_COMPOSITE` decomposition subgraphs relate to the call site.
- `Buffer.offset` threshold: schema says "> 1", Netron tests `!== 0` (also noted for Circle); which writers emit 3c external buffers and where the data sits (appended after the flatbuffer? before the zip?).
- `ExternalBuffer.packing` string values and how `group.name` resolves to a file; which tools write them (3d is recent: tool support not researched).
- `CONVERSION_METADATA` schema (`conversion_metadata.fbs`, same directory as the old schema path; not read).
- Release mapping: which TF/LiteRT version introduced INT4/BFLOAT16/INT2/UINT4/FP8 and 3c/3d (git history of `schema.fbs`, not researched). The LiteRT repo (google-ai-edge/LiteRT, the TFLite successor) and a possible `.litertlm` format are not researched (see FORMAT-mediapipe.md for LiteRT-LM); no task exists for LiteRT-LM.
- Public tiny samples with a real `TFLITE_METADATA` + associated files (FORMAT-mediapipe.md lists `custom_gesture_classifier.tflite`, 6,872 bytes); sha256 of the local sample if it is to be used as a test vector.
- Ultralytics origin of the local sample's `metadata.json` member (unconfirmed producer).
- Correct `ident/extensions.py` `tflite` entry: the `exts` list is copied from Netron's registration (most entries are other formats); a content regex `^....TFL3` is the real discriminator.
- SavedModel/Keras/H5 siblings (`.lite` appears in the `keras` Netron registration too, `view.js:7291`): not TFLite signals by themselves.
- Related formats without tasks (named only): LiteRT-LM, TOSA, MindIR, IREE.

## Test vectors
not covered in breadth pass. Candidate: the local sample (root offset 28, `Model.version` 3, EOCD at file offset 36,832,403, appended member `metadata.json`).

Priority note: Phase A: status=identified schema=official netron=yes samples=local blockers=none family=FlatBuffers effort=S
