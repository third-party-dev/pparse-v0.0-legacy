# FORMAT: circle

Status: researched   Updated: 2026-12-04
(researched = from sources only, nothing confirmed on bytes)
Blocked: none
Producer(s): Samsung ONE (On-device Neural Engine) toolchain: `tflite2circle`, `onnx2circle`/circle-mlir, `circle2circle` and other `circle-*` tools; TICO (PyTorch to Circle)        Extensions: .circle (also a `flatc --json` text form, `.json`)        Backlog: TASK-27

Resolution: the task text and the `circle` entry in `ident/extensions.py` are wrong
about what this is. `.circle` is the **Samsung Circle** model format, a
FlatBuffers file (schema `circle_schema.fbs`, namespace `circle`, root type
`Model`, `file_identifier "CIR0"`) derived from the TensorFlow Lite schema and
produced by Samsung's ONE compiler toolchain. It is not related to "Circle Inc."
(circleinc.ai, `maintainer`/`purpose`/`links` in `ident/extensions.py:120-130`),
and nothing read says it serializes to Parquet/Protobuf/ONNX (the `notes` entry
there). The commented probe hint `[/^....CIR0/]` in `extensions.py:122` is
correct: it matches Netron's `source/view.js:7316`
(`this.register('./circle', ['.circle'], [], [/^....CIR0/])`). The
`ident/extensions.py` entry (maintainer, purpose, links, notes) should be
rewritten when this parser lands.

## Sources
| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| https://raw.githubusercontent.com/Samsung/ONE/master/res/CircleSchema/0.10/circle_schema.fbs (accessed 2026-12-04; sha256 d995cda8...9d18, 47218 bytes, also served at `nnpackage/schema/circle_schema.fbs` with the same size) | official | full schema: `file_identifier "CIR0"` (l.45), `file_extension "circle"` (l.47), `namespace circle` (l.42), `root_type Model` (l.1810), revision history (l.16-39), `TensorType` (l.53-), `Tensor` (l.277), `Buffer` (l.1730), `Operator` (l.1652), `SubGraph` (l.1702), `Model` (l.1777), `BuiltinOperator` (l.327-), `QuantizationDetails` (l.114) | line numbers from the local copy (raw fetch). Header: Samsung copyright + TensorFlow Authors copyright, Apache-2.0 (l.1-13) |
| https://raw.githubusercontent.com/Samsung/ONE/master/res/CircleSchema/{0.3,0.4,0.5,0.6,0.7,0.8,0.9}/circle_schema.fbs (HTTP 200 on 2026-12-04; 0.1 and 0.2 returned 404; not read) | official | per-version archived schemas | only existence checked |
| https://github.com/Samsung/ONE (accessed 2026-12-04) | official | project repo (tools, runtime `onert`, `nnpackage` spec) | repo-level `LICENSE` lists several licenses (Apache-2.0, MIT, BSD-2/3-Clause, MPL-2.0 per fetch summary); the schema file itself carries an Apache-2.0 header |
| https://raw.githubusercontent.com/Samsung/ONE/master/nnpackage/spec/10_packaging_and_manifest.md (accessed 2026-12-04) | official | nnpackage layout: `MANIFEST` JSON in `metadata/`, model files such as `encoder.circle`, `subgraph_index` ("used by Circle and TensorFlow Lite", l.96) | partial grep only |
| https://pypi.org/pypi/circle-schema/json (accessed 2026-12-04) | official | PyPI `circle-schema` 0.10.1, "Python bindings for circle schema for project ONE", one wheel 1,265,155 bytes uploaded 2025-10-29; releases 0.9.0, 0.9.1, 0.9.2, 0.10.0, 0.10.1 | license field empty on PyPI; wheel not downloaded |
| https://pypi.org/pypi/tico/json (accessed 2026-12-04) | official (Samsung) | TICO 0.3.0, converts exported PyTorch modules to `.circle` (`circle_model.save('add.circle')` per search summary) | candidate small-sample producer |
| https://nnfw.readthedocs.io/en/stable/compiler/frontend.html (accessed 2026-12-04) | official | lists converters `tflite2circle`, `onnx2circle`, `tf2circle` | fetch returned only the nav menu |
| Netron `source/circle.js`, `source/circle-schema.js`, `source/circle-metadata.json` (local checkout dd82f5d, accessed 2026-12-04) | RE (third-party reader, schema generated from the official `.fbs`) | detection (`circle.js:9-18`), graph/tensor construction, op naming, external-buffer reading, trailing zip attachments (`circle.js:44-55`) | Netron license MIT (Lutz Roeder). Registered for `.circle` at `view.js:7316` |
| Web search results (2026-12-04, pages not fetched) | folklore | a vulnerability write-up calls `.circle` ONE's native model format; Hugging Face PoC repos with malformed `.circle` files exist | untrusted, malicious-sample risk: do not download those |

Netron reader: yes (`source/circle.js`, `source/circle-schema.js`, `source/circle-metadata.json`).

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| `Model.version:uint` (slot 4) carries the **schema (major) version**; "Major version is schema version. We keep schema version if it is compatible. Minor version is for human communication. It will not be stored in circle model." (`circle_schema.fbs` l.18-23). Netron prints it as `Circle v<version>` (`circle.js:72-73`) | ONE release 1.24.0 upgraded the schema to 0.5 (search summary of GitHub releases, unconfirmed) | Minor revisions (l.25-39): 0.0 based on TFLite v1.13.1; 0.1 TF v2.2-rc2 + `BATCH_MATMUL`, `FLOAT64`, `asymmetric_quantize_inputs`; 0.2 `BCQ_GATHER`, `BCQ_FULLY_CONNECTED`; 0.3 `SHUFFLED16x1FLOAT32`; 0.4 TFLite v2.7.0; 0.5 v2.10.1; 0.6 v2.13.0; 0.7 v2.15.0 + `data_format` deprecated in SubGraph; 0.8 `GRU` op, `UINT4`; 0.9 `GGML_Q{X}_{Y}` types, weight compression option, `ROPE`, `MXFP4`, `MXINT8`, `MXQuantization`; 0.10 TFLite v2.20.0, `RUN_MODEL` and `ATTENTION` ops | none local |

Which value of `Model.version` the writer stores for each minor revision is
not stated (the minor is "not stored"): open question. Backward compatibility
across schema changes follows FlatBuffers rules (fields appended, unknown
fields ignored), so a reader built from 0.10 should read older files; an
older reader meeting newer enum values (negative `TensorType`, ops above 127)
is the practical risk.

## Samples
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| none local (`find tests -iname "*.circle"` empty) | | | | | | |

- No public tiny `.circle` sample found in this pass (the ONE repo's `res/` appears to hold recipes and schema archives, not binaries; not exhaustively checked). The Hugging Face PoC repos found by search contain deliberately malformed files: do not use.
- Local TFLite model for conversion tests: `tests/data/models/yolo/yolov5su_float32.tflite` (large; a tiny TFLite is preferable).
- Generate small ones, license-clean: (a) `flatc -b` on a hand-written JSON `Model` (Netron also accepts the JSON text form, see Identification) compiled against the official `.fbs`, giving a controlled file with `CIR0`; (b) `tflite2circle in.tflite out.circle` (ONE build) on a tiny TFLite; (c) `tico` (PyPI) converting a small exported PyTorch module, e.g. an `add` module; (d) `circle-schema` Python bindings (wheel, 1.2 MB) for programmatic writing.
- Producer toolchain: ONE (`tflite2circle`, `onnx2circle`, `circle2circle`), TICO, or `flatc` + the `.fbs`.

## Schema and family
- Schema: official (`circle_schema.fbs`, ONE repo), FlatBuffers `.fbs`, Apache-2.0 (header l.4-13; TensorFlow Authors copyright retained), shippable under `src/thirdparty/pparse/data/fbs/circle/` with the header kept and pinned to a ONE tag/commit. Repo-level LICENSE is multi-license, so cite the file header.
- Relation to the schema already bundled: the TFLite `schema.fbs` in `data/fbs/tflite/` is a near subset. Comparing the `Model`, `OperatorCode` and `QuantizationParameters` tables with the Circle 0.10 ones (comments and blanks stripped) gave no differences; Circle adds `Buffer.offset/size` (ulong), `Tensor.compression_type`, `SubGraph.deprecated_data_format/debug_metadata_index`, `Operator.large_custom_options_offset/size`, `builtin_options_2`, `debug_metadata_index`, plus a larger `TensorType`/`BuiltinOperator`/`QuantizationDetails` (local diff of the two files, 2026-12-04). So the `TFL3` and `CIR0` layouts differ in file identifier, enum values and a few trailing fields, not in root structure.
- Netron reader: yes (`source/circle.js`).
- Family (§4 catalog): FlatBuffers (file identifier at offset 4). Parser to copy: `lazy/flatbuffers` with a `data/fbs/circle/schema.json` generated like the TFLite one (`data/fbs/README.md`, `flatc --bfbs` route); View layer: copy `view/tflite.py` (see Tensors for the dtype pitfall). No new container type needed.

## Identification
- Magic / signature: FlatBuffers file identifier `CIR0` at bytes 4-7. Sources: schema `file_identifier "CIR0"` (`circle_schema.fbs` l.45); Netron `circle-schema.js:3638-3639` (`identifier(reader)` compares to `'CIR0'`), `circle.js:9-12`; `view.js:7316` regex `/^....CIR0/`. Unconfirmed on bytes (no sample).
- Extensions: `.circle` (schema `file_extension "circle"`, l.47). A JSON text form (`flatc --json`) is also accepted by Netron when top-level JSON has `subgraphs` and `operator_codes` (`circle.js:13-16`); registered in Netron only for `.circle` (`view.js:7316`), so the JSON route is by content. `ident/extensions.py` lists only `.circle`.
- Cheap structural checks (<=4 KiB head): u32 LE root offset at 0 with 8 <= root < file size; at the root table, an soffset to its vtable; `Model` vtable slots: version 4, operator_codes 6, subgraphs 8, description 10, buffers 12, metadata_buffer 14, metadata 16, signature_defs 18 (`circle-schema.js:3652-3659`). Last-4 KiB check: FlatBuffers are not footer-indexed; but Netron additionally tries `zip.Archive.open(stream)` on the whole file and exposes zip entries as attachments (`circle.js:44-55`, errors ignored), so a zip end-of-central-directory record (`PK\x05\x06`) in the last ~64 KiB would mean appended metadata (TFLite convention; whether Circle producers do this is unconfirmed).
- Distinguish from: TFLite (`TFL3` at 4, same table shapes: `lazy/flatbuffers` probe currently claims `TFL3` only, `lazy/flatbuffers/__init__.py:222-224`), other FlatBuffers files by identifier (`ARMN`, MNN and RKNN have none). A `.circle` file whose bytes 4-7 are `TFL3` would be a TFLite file renamed; the converse is unknown.
- Probe design: Rank.STRUCTURE on `head[4:8] == b"CIR0"`; Rank.EXTENSION on `.circle` with a plausible root offset (as the MNN branch does); `.json` text form out of scope until a flatbuffers-JSON path exists (same issue as armnn).

## File map
not covered in breadth pass (FlatBuffers layout: root offset, vtables, tables, vectors, strings; plus, per the schema, an optional out-of-flatbuffer data area)

| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0 | 4 | root table offset (u32 LE) | flatbuffers | unconfirmed (FlatBuffers convention) | no |
| 4 | 4 | file identifier `CIR0` | ASCII | unconfirmed (schema l.45) | no |
| `Buffer.offset` | `Buffer.size` | external buffer data, "outside flatbuffers", for models larger than 2 GB | raw bytes | unconfirmed (schema l.1733-1738; Netron seeks to `offset` and reads `size`, `circle.js:106-112`, `circle.js:448-452`) | no |

Offsets of `Buffer.offset` are relative to the beginning of the file and "only valid if > 1" per the schema comment (l.1735-1736), whereas Netron tests `!== 0n` (`circle.js:106`): minor discrepancy, unconfirmed which is right for writers. The same scheme exists for `Operator.large_custom_options_offset/size` (l.1688-1689; not read by Netron as far as `circle.js` shows: unconfirmed).

## Structures
Source-stated, unconfirmed (from `circle_schema.fbs` via Netron `circle-schema.js`):
- `Model` (root): `version:uint`, `operator_codes:[OperatorCode]`, `subgraphs:[SubGraph]` (0th is main), `description:string`, `buffers:[Buffer]` (0th must be an empty sentinel), `metadata_buffer:[int]` (deprecated), `metadata:[Metadata]`, `signature_defs:[SignatureDef]` (`.fbs` l.1777-1808; `circle-schema.js:3652-3659`).
- `Buffer`: `data:[ubyte] (force_align: 16)`, `offset:ulong`, `size:ulong` (`.fbs` l.1730-1739; `circle-schema.js:3560-3576`).
- `Tensor`: `shape:[int]`, `type:TensorType` (byte), `buffer:uint`, `name:string`, `quantization:QuantizationParameters`, `is_variable:bool`, `sparsity:SparsityParameters`, `shape_signature:[int]`, `has_rank:bool`, `variant_tensors:[VariantSubType]`, `compression_type:CompressionType` (NONE=0, HUFFMAN=1) (`circle-schema.js:263-282`, `258-261`).
- `QuantizationParameters`: `min`, `max`, `scale` (float vectors), `zero_point:[long]`, `details:QuantizationDetails` union (`CustomQuantization`, `MXQuantization{axis}`, `BlockwiseQuantization{scales,zero_points,block_size}`), `quantized_dimension:int` (`circle-schema.js:103-111`; union members `.fbs` l.114-118, 108-112).
- `SubGraph`: `tensors`, `inputs`, `outputs` (tensor indices), `operators` (execution order), `name`, `deprecated_data_format`, `debug_metadata_index` (`circle-schema.js:3533-3541`).
- `Operator`: `opcode_index:uint`, `inputs:[int]` (-1 = optional absent), `outputs:[int]`, `builtin_options` (union), `custom_options:[ubyte]` + `custom_options_format` (FLEXBUFFERS), `mutating_variable_inputs`, `intermediates`, `large_custom_options_offset/size`, `builtin_options_2` (second union), `debug_metadata_index` (`.fbs` l.1652-1698).
- `OperatorCode`: `deprecated_builtin_code:byte`, `custom_code:string`, `version:int=1`, `builtin_code:BuiltinOperator` (int32); effective code is `max(deprecated_builtin_code, builtin_code)` (Netron `circle.js:86`; `.fbs` l.1606-1624).
- `SignatureDef`: `inputs`/`outputs:[TensorMap{name,tensor_index}]`, `signature_key`, `subgraph_index` (`circle-schema.js:3613-3620`).

## Tensors
- Metadata: `Tensor` in each `SubGraph.tensors`: name, shape (and `shape_signature` with -1 for dynamic dims, preferred by Netron, `circle.js:506`), dtype (`type`), quantization (per-tensor or per-axis scale/zero_point with `quantized_dimension`; MX and blockwise via `details`), sparsity (`SparsityParameters`: traversal_order, block_map, dim_metadata), `is_variable`, `has_rank`. Layout is operator-specific, "builtin ops use [batch, height, width, channels]" (NHWC, `.fbs` Tensor comment). Row-major index mapping stated in the schema comment ("if `shape` is [4,3,2], index [i,j,k] maps to data_buffer[i*3*2 + j*2 + k]").
- Data: `Buffer` indexed by `Tensor.buffer` (0 = no data / activation). Either inline in `Buffer.data` (16-byte `force_align`, little-endian target) or, for large models, at absolute file `offset` with `size` bytes ("outside of flatbuffers"). String tensors (type 5): int32 count, int32 offset table, then UTF-8 payloads (Netron `circle.js:458-486`, approx, unconfirmed against the schema). Weight compression: `Tensor.compression_type = HUFFMAN` (`circle-schema.js:258-261`); its stream layout is not described in the sources read: open question. GGML-style types keep their scale parameters inside the buffer, "not in QuantizationParameters" (`.fbs` l.80-83).
- dtype mapping (`TensorType`, `circle-schema.js:3-31`, `.fbs` l.53-91) to decision-2 registry names:
  | id | Circle name | registry candidate |
  | --- | --- | --- |
  | 0 | FLOAT32 | F32 |
  | 1 | FLOAT16 | F16 |
  | 2 | INT32 | I32 |
  | 3 | UINT8 | U8 (+quant) |
  | 4 | INT64 | I64 |
  | 5 | STRING | string tensor, no fixed width |
  | 6 | BOOL | BOOL |
  | 7 | INT16 | I16 |
  | 8 | COMPLEX64 | C64 (registry entry unknown) |
  | 9 | INT8 | I8 (+quant) |
  | 10 | FLOAT64 | F64 |
  | 11 | COMPLEX128 | C128 (registry entry unknown) |
  | 12 | UINT64 | U64 |
  | 13 | RESOURCE | opaque (experimental) |
  | 14 | VARIANT | opaque (experimental, `variant_tensors` subtype) |
  | 15 | UINT32 | U32 |
  | 16 | UINT16 | U16 |
  | 17 | INT4 | I4 (packing not stated; the TFLite convention is two values per byte, unconfirmed) |
  | 18 | BFLOAT16 | BF16 |
  | -1 | UINT4 | U4 (packing unstated) |
  | -2/-3/-4/-5 | GGML_Q4_0 / Q4_1 / Q8_0 / Q8_1 | ggml block formats, scales inside buffer (overlaps the gguf quant types) |
  | -6 | MXFP4 | block microscaling; `MXQuantization.axis` |
  | -7 | MXINT8 | block microscaling; `MXQuantization.axis` |
- Pitfall for reuse of `view/tflite.py`: `Tensor.get_type` reads the dtype byte with `struct.unpack('B', ...)` and its map stops at id 16 (`view/tflite.py:36-47, 55-60`), so Circle's negative ids (UINT4, GGML_*, MX*) would read as 255..250 and miss the map, and ids 17 and 18 are absent. A Circle view needs a signed read (`b`) and the extended map.
- Netron lower-cases the enum name as dtype and special-cases `BOOL` to `boolean` (`circle.js:506-511`).

## Graph
- Shape: a list of subgraphs, `subgraphs[0]` is the main one (`.fbs` Model comment). Each subgraph: `tensors`, graph `inputs`/`outputs` (tensor indices), `operators` in execution order. Edges are tensor indices (an Operator's `inputs`/`outputs` index `SubGraph.tensors`); optional absent inputs are -1.
- Node record: `opcode_index` into `Model.operator_codes`; the builtin code is a `BuiltinOperator` (int32; range -9 `ATTENTION` to 209 `STABLEHLO_CASE` in the 0.10 schema, `.fbs` l.328 and l.553; `PLACEHOLDER_FOR_GREATER_OP_CODES = 127` at l.469) or `CUSTOM` with `custom_code`. Circle-specific ops use negative ids (`BCQ_GATHER` -4, `BCQ_FULLY_CONNECTED` -3, `INSTANCE_NORM` -2, ..., `GRU` -5, `RMS_NORM` -6, `ROPE` -7, `RUN_MODEL` -8, `ATTENTION` -9; `.fbs` l.327-335, `circle-schema.js:298-304`). Attributes: typed `builtin_options` union (`BuiltinOptions`, `.fbs` l.558-) plus `builtin_options_2` (l.695-), or FlexBuffers `custom_options` (`circle.js:327-330`; pparse parser `lazy/flexbuffers`, see FORMAT-flexbuffers.md, not yet wired to the flatbuffers parser). Op names for display come from `circle-metadata.json` (1219 lines).
- Control flow: `IF` (118), `WHILE` (119) and `CALL_ONCE` (129) (`.fbs` l.460-471) reference other subgraphs by index through their options (inherited from TFLite; not checked here). `STABLEHLO_COMPOSITE` has `decomposition_subgraph_index` (`.fbs` StableHLOCompositeOptions, l.1637-). `RUN_MODEL` op (0.10) presumably references another model: semantics not read, open question.
- Signatures: `signature_defs` map names to tensor indices per subgraph (`SignatureDef.subgraph_index`).
- Constants: tensors whose `Buffer` has data (or external offset/size) are initializers; Netron treats them so (`circle.js:200`).

## Provenance metadata
- `Model.description:string`; `Model.metadata:[Metadata{name,buffer}]` pointing into `buffers` (and the deprecated `metadata_buffer`). Netron reads `min_runtime_version` (UTF-8 string) and `TFLITE_METADATA` (an embedded flatbuffer with its own identifier, via `ModelMetadata`) (`circle.js:96-130`). `SubGraph.name`, `Tensor.name`. `debug_metadata_index` on SubGraph/Operator indexes "operators_debug_metadata"/"subgraphs_debug_metadata" lists whose location is not defined in the schema read (probably metadata entries; unconfirmed). No producer or version string field other than `description`/metadata entries.

## Companion files and dependencies
- None for single files: weights are inline in `Buffer.data`, or appended and addressed by `Buffer.offset/size` in the same file (models over 2 GB).
- nnpackage directories hold one or more `.circle` files plus `metadata/MANIFEST` (JSON) (`nnpackage/spec/10_packaging_and_manifest.md`, l.17-31, l.141-151): the `MANIFEST` is a separate file set, to be handled by the scanner `Claim` family, not by this parser. Only the nnpackage pointers were read.
- Possible trailing zip attachments (see Identification): pparse already has `lazy/zip` (including zip64), so no `pparse-cont` task is needed. No missing container types for this format (FlatBuffers, zip and JSON parsers exist).

## Schemas
Not shipped yet. Plan: add `circle_schema.fbs` (pin a ONE tag/commit, keep the Apache-2.0/Samsung/TensorFlow header) under `data/fbs/circle/`, generate `schema.json` as for TFLite (see `data/fbs/README.md`). Check the JSON-converted schema path copes with the two unions (`BuiltinOptions` has >100 members; `BuiltinOptions2`), `QuantizationDetails`, `[long]`, `[bool]` vectors, `ulong`, `force_align` and negative enum values (new relative to TFLite).

## Inferences
None (no sample available for a fingerprint check).

## Open questions / next session
- Obtain or generate a `.circle` (see Samples) and confirm `CIR0` at bytes 4-7, root offset sanity, `Model.version` value, and whether any trailing zip is present.
- `Model.version` value per minor schema (0.x) revision; what old files (schema 0.0-0.4) look like and whether they carry `CIR0`.
- Whether `Buffer.offset` threshold is `> 1` (schema comment) or `!= 0` (Netron); what writers emit; whether external data follows the flatbuffer or is interleaved.
- HUFFMAN `compression_type` stream layout (ONE `circle-*` tool sources would define it); INT4/UINT4 packing; GGML and MX block byte layouts.
- Meaning and location of the `debug_metadata_index` lists; `RUN_MODEL` semantics (a reference to another model file?).
- `ident/extensions.py` correction (maintainer Samsung Electronics, purpose, links) and whether to also register the JSON text form.
- Whether the hand-written `view/tflite.py` can be generalised (dtype signedness, extended dtype map) or Circle should be a thin subclass.

## Test vectors
not covered in breadth pass

Priority note: Phase A: status=researched schema=official netron=yes samples=none blockers=none family=FlatBuffers effort=S
