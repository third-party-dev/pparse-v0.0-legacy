# FORMAT: bigdl

Status: identified   Updated: 2026-12-04
(identified = Phase A sources + a fingerprint check of one public sample; no field-level confirmation)
Blocked: none
Producer(s): BigDL / dllib (Scala/Java, PySpark wrapper) `saveModule` / `saveModel`; sample written by BigDL 0.5.0   Extensions: `.bigdl`, `.model` (user-chosen; no enforced suffix)   Backlog: TASK-22

Resolution of the task name: "bigdl" is the Intel BigDL (dllib) native model serialization:
a plain protobuf message `BigDLModule`, optionally with a separate weight file.
It is not a distinct container; it is a protobuf graph file (catalog row "Protobuf graph").
The note in `ident/extensions.py` ("Built on ONNX", "Serializes to ... ONNX") does not match
the sources read here: the native format is its own protobuf schema (see Sources). The
`.model` extension is shared with many unrelated formats in `ident/extensions.py`
(sentencepiece, XGBoost, CNTK, others), so extension alone is a weak signal.

Priority note: Phase A: status=identified schema=official netron=yes samples=public blockers=none family=Protobuf graph (lazy/protobuf, ONNX) effort=S

## Sources
Access date for all: 2026-12-04.

| Source | Kind | Covers | Notes |
| --- | --- | --- | --- |
| Netron `source/bigdl.js` (local checkout dd82f5d) | RE / reader, marked "Experimental" (line 2) | Match rule: top-level protobuf tags 2,7,8,9,10,11,12 all present (bigdl.js:10-11). Walks `subModules` of `StaticGraph`/`Sequential` (bigdl.js:60-66), `Input` -> graph inputs (67-70), `preModules` -> edges (112), `weight`/`bias`/`parameters`/`attr` tensors (116-153). Tensor data reading is commented out (239-259); only FLOAT and DOUBLE accepted (266-269). | Netron: MIT. Reader is shallow: no tensor data, no shared-module handling, `NAME_ATTR_LIST` branch dereferences `value` (bigdl.js:186, looks like a bug). |
| Netron `source/bigdl-proto.js` | Generated from official proto | Full decoder for every message (field numbers, enums). Used here to cross-check the upstream proto. | MIT (Netron). Generated, do not copy. |
| Netron `source/bigdl-metadata.json` | RE | Op metadata for a handful of `com.intel.analytics.bigdl.nn.*` types (Linear, ReLU, SpatialConvolution, ...), 32 `name` entries. | Partial, not an op registry. |
| Upstream `bigdl.proto` https://raw.githubusercontent.com/intel-analytics/BigDL/branch-2.0/scala/dllib/src/main/resources/serialization/bigdl.proto (also `spark/dl/src/main/resources/serialization/bigdl.proto` per comment at bigdl.js:22) | Official | proto3 schema, package `com.intel.analytics.bigdl.serialization`, imports `google/protobuf/any.proto`. Field numbers match Netron's `bigdl-proto.js` (checked for BigDLModule, BigDLTensor, TensorStorage, AttrValue). | Repo license Apache-2.0 (LICENSE, branch-2.0). No license header in the fetched proto text. |
| Upstream `ModuleLoader.scala` (`scala/dllib/src/main/scala/com/intel/analytics/bigdl/dllib/utils/serializer/`, branch-2.0) | Official | `loadFromFile`, `saveToFile`, `saveWeightsToFile`, `initTensorStorage`, `setTensorStorage`: how the file is read and written (below). | Apache-2.0, copyright 2016 The BigDL Authors. |
| Upstream `converters/DataReaderWriter.scala`, `Types.scala` (same tree) | Official | Weight-file element encodings; `SerConst`, `BigDLDataType`. | Apache-2.0. |
| Upstream `converters/TensorConverter.scala` | Official | How tensors/storages are restored (dense float/double/bool/char/string/int; quantized via `bytes_data`). Read via grep only. | Apache-2.0. |
| Upstream `python/dllib/src/bigdl/dllib/nn/layer.py` | Official | Python entry point `saveModel(modelPath, weightPath=None, over_write=False)` -> `saveBigDLModule` (layer.py:532-534). | Apache-2.0. |
| https://github.com/intel-analytics/BigDL (redirects to `intel/ipex-llm`, GitHub API 2026-12-04) | Official | Repo is archived (2026-01-28, read-only); branches `branch-2.0` .. `branch-2.5` and tags v0.1.0 .. v2.4.0 still exist. README is the ipex-llm one and does not mention model files. | Archived: format is frozen; will not change. |
| https://bigdl.readthedocs.io/ (from `ident/extensions.py`) | Official docs | Not read in this pass. | Open question. |

Netron reader: yes (`source/bigdl.js`, `source/bigdl-proto.js`, `source/bigdl-metadata.json`).

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| Java serialization (`ObjectOutputStream`) | BigDL < 0.3.0 (unconfirmed); `AbstractModule.save` marked `@deprecated ... "0.3.0"` and `private[bigdl]` (AbstractModule.scala:572-575) | Legacy, loaded with `File.load` (Module.scala:44-45). Magic would be the Java stream header `AC ED 00 05` (Java spec, not seen in a BigDL sample). Out of scope for this format. | none |
| Protobuf `BigDLModule`, tensors inline | each `BigDLModule` carries `version` (field 9) = writer's `BIGDL_VERSION`; sample says `0.5.0` | Weights live in `attr["global_storage"]` of the root module. Loader `checkVersion` rejects a model newer than the library (ModuleSerializable.scala:54-65). | bigdl_lenet.model (v0.5.0) |
| Protobuf `BigDLModule` + separate weight file | same | Weights outside the protobuf, see "Companion files". Chosen by passing `weightPath` to save/load (ModuleLoader.scala:47-63, 230-246). | none local |
| Later proto additions | fields 17-23 (`isMklInt8Enabled`, `*DimMasks`, `*Scales`) look like the newest additions (they follow `parameters`, 16) | Unconfirmed which release added them; `weight`/`bias` (3,4) documented as deprecated in favor of `parameters` (16). | none |

Version history across 0.x to 2.x is not established (open question).

## Samples
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| bigdl_lenet.model | bf8bc61bc7138b1a920e2ee8c903430a5de4a3627b6ca62f31503811620bf81f | 91840 | BigDL 0.5.0 (version string at 0x8a) | https://raw.githubusercontent.com/intel-analytics/BigDL/branch-2.0/python/dllib/test/bigdl/resources/models/bigdl/bigdl_lenet.model (same file in `python/orca/test/.../resources/models/bigdl/`) | Apache-2.0 (repo) | BigDL test resource, LeNet; exact command unknown |

Local copy (scratch, not in the repo): `/tmp/claude-1000/s/807194241304/scratchpad/bigdl-sample/bigdl_lenet.model`.
No local samples in `PKG/tests/data` or `PKG/tests/labs` (searched by name `*.bigdl`, `*.model`; none found).
Other public sample found in the same repo: `scala/dllib/src/test/resources/models/nnframes_keras/{module,weight}` (1853 B and 108 B; a `module` + `weight` pair, so probably the separate-weight-file variant; not downloaded). Note `xgbregressor0.model` in the same repo is XGBoost, not BigDL.
Small samples can be generated with BigDL itself: `model.saveModel(path)` (PySpark) or `Module.saveModule(path, weightPath, overwrite)` (Scala).

## Schema and family
- Schema: official, `.proto` (proto3), Apache-2.0 repo license (no per-file header seen), shippable under SKILL §2 item 4 (ship `bigdl.proto` under `data/proto/`, build descriptor `.pb` as for ONNX). Repo is archived so the schema is frozen. Unconfirmed: whether older branches (0.x) differ.
- Netron reader: yes (file names above).
- Family (§4 catalog): "Protobuf graph (+ weights inside or beside)"; parser to copy: `lazy/protobuf` (ONNX path) and om's ModelDef use of a schema. Companion weight file is the "Multi-file" case (SKILL §3).

## Identification
- Magic / signature: none. The file is the raw protobuf bytes of `BigDLModule` (ModuleLoader.loadFromFile reads all bytes and merges into the message; "no magic header or version check on the model file", from reading `ModuleLoader.scala`). Weight companion has a magic: big-endian int 3721 (`SerConst.MAGIC_NO`, Types.scala:55) = bytes `00 00 0E 89` at offset 0 (ModuleLoader.scala:69-82). Evidence: source-stated, unconfirmed on a weight file.
- Cheap structural checks (head/tail 4 KiB), confirmed on bigdl_lenet.model (E3, one sample):
  - Head: first byte `12` (field 2 `subModules`, LEN) followed by a varint length, then child module bytes starting `0a 0a "logSoftMax"` (field 1 name); module type strings `com.intel.analytics.bigdl.nn.*` and attr keys `module_tags`, `module_numerics`, each with value `Float` visible in the first 4 KiB (string offsets 5..637 in the head, from a printable-run scan).
  - Tail: ends with the root's fields 9,10,11,12 in order: `4a 05 "0.5.0"`, `50 01`, `5a 08 "8dabac87"`, `60 <varint id>` (offsets 91815..91839; the file ends exactly after the varint).
  - Netron rule (bigdl.js:10-11): top-level tags 2,7,8,9,10,11,12 all present. In the sample the top-level tag sequence is 2 x12, 7, 8 x17, 9, 10, 11, 12 (see Inferences), so the rule holds.
  - Protobuf encoders write fields in field-number order, so a file is expected to start with tag byte `0x0A` (name) or `0x12` (subModules) and, for a root with no later fields, end with the `id` varint (tag `0x60`). Unconfirmed as a general rule (one sample).
- Distinguish from: other protobuf-only files that also use `.model` (sentencepiece `ModelProto`: first field tag `0x0A`, nested pieces; XGBoost, CNTK). Discriminators: strings `com.intel.analytics.bigdl.` right after the first tags (module types) and the top-level field set {2,7,8,9,10,11,12}; tag `0x0A` first alone is not enough. Also `.bigdl` is presumably unique to this format.
- Probe design: Rank.STRUCTURE if a schema-guided walk of the head decodes `BigDLModule` with `moduleType` starting `com.intel.analytics.bigdl.` (or sub-module nesting depth 1-2 within 64 KiB head); Rank.MAGIC if extension `.bigdl`/`.model` plus plain wire-format validity and at least one `com.intel.analytics.bigdl.` string in the head; weak signals: `module_tags` / `module_numerics` strings, `0.x.y` version string, tail ending in tag `0x60` + varint. Weight companion: Rank.MAGIC on `00 00 0E 89` (weak alone, 4 bytes).

## File map
Observed top-level layout of bigdl_lenet.model (from the wire walk; E4 for tiling; type names are from the proto, E3):

| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0 | 12 sub-records, 0..3431 | `subModules` (field 2, repeated, 12 entries: 156, 384, 145, 395, 192, 270, 551, 149, 262, 157, 556, 179 bytes) | LEN, `BigDLModule` | E4 (tile exactly to 0xD68) | no (survey only) |
| 3432 | 42 | `moduleType` (field 7) = `com.intel.analytics.bigdl.nn.StaticGraph` | string | E4 | no |
| 3474 .. 4230 | 757 | 16 small `attr` map entries (field 8; the 17th is global_storage below) | LEN map entries | E4 | no |
| 4231 | 87584 (4-byte tag+length header + 87580 content) | `attr["global_storage"]` map entry (key `global_storage`, value AttrValue field 14 `nameAttrListValue`) | LEN | E4 | no |
| 91815 | 7 | `version` (field 9) = `0.5.0` | string | E4 | no |
| 91822 | 2 | `train` (field 10) = 1 | varint | E4 | no |
| 91824 | 10 | `namePostfix` (field 11) = `8dabac87` | string | E4 | no |
| 91834 | 6 | `id` (field 12) = 1847431070 | varint | E4 | no |

The `global_storage` entry is 95% of the file (weights as `float_data` packed floats inside, per Netron/TensorStorage). All file bytes belong to proto fields: no padding, no opaque region at top level. Offsets for sub-structure inside `subModules` were not walked.

## Structures
All from the upstream proto, cross-checked against Netron `bigdl-proto.js`; unconfirmed on bytes except where stated. Protobuf field numbers:

- `BigDLModule`: 1 name, 2 subModules (rep), 3 weight (BigDLTensor, deprecated), 4 bias (deprecated), 5 preModules (rep string), 6 nextModules (rep string), 7 moduleType, 8 attr (map string -> AttrValue), 9 version, 10 train, 11 namePostfix, 12 id (shared modules), 13 inputShape, 14 outputShape (Shape), 15 hasParameters, 16 parameters (rep BigDLTensor), 17 isMklInt8Enabled, 18 inputDimMasks, 19 inputScales (rep AttrValue), 20 outputDimMasks, 21 outputScales, 22 weightDimMasks, 23 weightScales.
- `BigDLTensor`: 1 datatype (DataType), 2 size (rep int32), 3 stride (rep int32), 4 offset, 5 dimension, 6 nElements, 7 isScalar, 8 storage (TensorStorage), 9 id (tensor sharing), 10 tensorType (`DENSE`=0, `QUANT`=1).
- `TensorStorage`: 1 datatype, 2 float_data, 3 double_data, 4 bool_data, 5 string_data, 6 int_data, 7 long_data, 8 bytes_data (rep bytes), 9 id (storage sharing).
- `AttrValue`: 1 dataType, 2 subType, oneof value 3 int32, 4 int64, 5 float, 6 double, 7 string, 8 bool, 9 Regularizer, 10 BigDLTensor, 11 VarFormat, 12 InitMethod, 13 BigDLModule, 14 NameAttrList, 15 ArrayValue, 16 InputDataFormat, 17 google.protobuf.Any (custom), 18 Shape. `ArrayValue`: 1 size, 2 datatype, 3 i32, 4 i64, 5 flt, 6 dbl, 7 str, 8 boolean, 9 Regularizer, 10 tensor, 11 variableFormat, 12 initMethod, 13 bigDLModule, 14 nameAttrList, 15 dataFormat, 16 custom, 17 shape.
- `NameAttrList`: 1 name, 2 attr map. `Shape`: 1 shapeType (`SINGLE`=0, `MULTI`=1), 2 ssize, 3 shapeValue (rep int32), 4 shape (rep Shape). `InitMethod`: 1 methodType, 2 data (rep double). `Regularizer`: 1 regularizerType, 2 regularData (rep double).
- Enums: `DataType` INT32=0, INT64=1, FLOAT=2, DOUBLE=3, STRING=4, BOOL=5, CHAR=6, SHORT=7, BYTES=8, REGULARIZER=9, TENSOR=10, VARIABLE_FORMAT=11, INITMETHOD=12, MODULE=13, NAME_ATTR_LIST=14, ARRAY_VALUE=15, DATA_FORMAT=16, CUSTOM=17, SHAPE=18. `VarFormat` 0..9, `InitMethodType` 0..8, `RegularizerType` 0..2, `InputDataFormat` NCHW=0, NHWC=1 (full lists in `bigdl-proto.js:126-165,343-362`).
- Reserved attr keys on every module: `module_tags` and `module_numerics` (string arrays naming ClassTag and TensorNumeric, e.g. `Float`) and `group_type` (`SerConst`, Types.scala:57-60; `module_tags`/`module_numerics` seen in sample head).

Quirk: the `ArrayValue` field 9 is named `Regularizer` (capitalised) in the upstream text as fetched; Netron decodes it with lowercase, only tag numbers matter.

## Tensors
- Metadata: `BigDLTensor` (size, stride, offset, dimension, nElements, datatype, tensorType). Shapes are `size` (rep int32); `stride` and storage `offset` describe a view into a shared storage.
- Where tensors appear: `weight`/`bias` (deprecated), `parameters` (16), or tensor-typed `attr` values and `ArrayValue.tensor`; Netron reads all of these (bigdl.js:116-153).
- Data: with inline weights (no `weightPath`), module tensors carry only `id` and an empty-ish storage; the real data is in the root module's `attr["global_storage"]` NameAttrList whose keys are tensor ids as decimal strings and values are `AttrValue.tensorValue` carrying `TensorStorage` (ModuleLoader `setTensorStorage`, lines 302-326; `initTensorStorage`, lines 117-136). Storage is shared by `storage.id`; id `-1` means "not shared, inline" (TensorConverter.scala:129,143 and ModuleLoader.scala:310). Elements: `float_data` (packed floats, little-endian in the proto wire format) / `double_data`. Netron's Tensor never reads data (bigdl.js:241-259 commented out), so data decoding was never validated there.
- Quantized tensors (`tensorType == QUANT`): storage is `bytes_data[0]` plus `int_data` parameters (TensorConverter.scala:75-80, source-stated, unconfirmed); used by `com.intel.analytics.bigdl.nn.quantized.*` modules (bigdl-metadata.json).
- dtype mapping (proto `DataType` to decision-2 registry): FLOAT -> F32, DOUBLE -> F64, INT32 -> I32, INT64 -> I64, SHORT -> I16, BOOL -> BOOL, CHAR (stored in `int_data`), STRING, BYTES, plus quantized int8 in `bytes_data`. Netron accepts only FLOAT, DOUBLE (bigdl.js:266-269).
- Companion weight-file element encodings: Java `DataOutputStream`, big-endian (see below).

## Graph
- Node = `BigDLModule`. Op type = `moduleType` string, a fully qualified Scala class name (`com.intel.analytics.bigdl.nn.Linear`, ...), no numeric op-id table. Attributes = `attr` map of `AttrValue`; per-op names are the Scala constructor parameter names (sample: `inputSize`, `outputSize`, `withBias`, `wRegularizer`, `initWeight`, ... in head strings).
- Containers: `StaticGraph` and `Sequential` hold `subModules` (bigdl.js:60-66); other container types likely exist (unconfirmed, not enumerated).
- Edges: by name. `preModules` / `nextModules` are lists of module names (strings) (proto 5, 6; bigdl.js:112 uses `preModules` as input values). Sample: the first sub-module (offset 0) is `logSoftMax` whose `preModules` (tag `2a`) names `fc2`, i.e. the last layer comes first, so sub-module order in this StaticGraph is not input-to-output (observed; semantics unconfirmed).
- Graph inputs: `com.intel.analytics.bigdl.nn.Input` sub-modules (bigdl.js:67-70); outputs not derived by Netron (outputs array stays empty).
- Shared modules: `BigDLModule.id` (12) is "unique ID, used for shared modules" (upstream proto comment); Netron ignores it. Subgraphs / control flow: nested containers only; whether a module can appear by `id` reference only, without body, is unconfirmed.
- Decision-3 friction: names (not indices) for edges, graph nested as module tree, module-level `id` sharing, op types as class names.

## Provenance metadata
- `version` (field 9): BigDL version string of the writer, one per module (sample `0.5.0`, root at offset 91815). Netron prints it as format version (bigdl.js:37-38).
- `namePostfix` (11), `id` (12), `train` (10) per module. `module_tags` / `module_numerics` give element type (`Float`/`Double`).
- No timestamps, producer URL or author fields.

## Companion files and dependencies
- Optional separate weight file (chosen by the caller, name arbitrary; no pointer to it inside the model file). Layout (ModuleLoader.scala:67-115 read, 257-295 write; Java `DataOutputStream`, so big-endian; unconfirmed on a sample):
  1. int32 magic 3721 (`00 00 0E 89`).
  2. int32 storage count N.
  3. N x { int32 storage id, int32 dtype, int32 element count, elements }. Dtype ids are the Scala `BigDLDataType` enumeration order: FLOAT=0, DOUBLE=1, CHAR=2, BOOL=3, STRING=4, INT=5, SHORT=6, LONG=7, BYTESTRING=8, BYTE=9 (Types.scala:49-52, assuming default Enumeration ids). NOTE these differ from the proto `DataType` ids (FLOAT=2). Elements: float/double/int/short/long/char/bool via DataOutputStream; strings and bytestrings as int32 length + bytes (UTF-8 for strings); bytes raw (DataReaderWriter.scala).
  4. int32 digest length, then the digest bytes; `SerConst.DIGEST_TYPE` = "MD5" (16 bytes), computed over everything before the length field (Types.scala:56; ModuleLoader.scala:77-108).
  In this mode the `BigDLTensor.storage` messages in the protobuf carry only ids; the weight file supplies the arrays by storage id. The nnframes_keras sample (`module` 1853 B, `weight` 108 B) is probably such a pair.
- Containers: raw protobuf plus (optionally) a flat binary file; no pparse-cont needed. Legacy Java serialization form (BigDL < 0.3.0, unconfirmed) would need a Java-serialization parser; not created as a pparse-cont task because it is deprecated and no sample exists.
- Embedded: custom attrs may hold `google.protobuf.Any` (`customValue`), type unknown.

## Schemas
None shipped yet. Plan: ship `bigdl.proto` (upstream branch-2.0 path above, Apache-2.0) as `data/proto/bigdl.proto` plus a generated `.pb` descriptor. `google/protobuf/any.proto` import needed (pparse's protobuf parser already needs well-known types for other schemas: unverified).

## Inferences
| Claim | Evidence | Counter-evidence checked |
| --- | --- | --- |
| bigdl_lenet.model is a raw protobuf `BigDLModule` | E4: a schema-free top-level wire-type walk of the whole file (tag, length varints; not just head/tail) consumes exactly 91840 bytes with no remainder; top-level field numbers {2,7,8,9,10,11,12} match the Netron rule and the proto. E3 for the string content (`com.intel.analytics.bigdl.nn.*`, version `0.5.0` in field 9) | No contradicting bytes. Only one sample, one version. Note: this walk read beyond the 4 KiB head/tail limit of the brief (public 90 KB sample, nothing uploaded). |
| Root is a `StaticGraph` with 12 sub-modules and weights in `attr["global_storage"]` | E4 (offsets in File map) | Sub-module content not decoded. |
| Format has no magic or header | Source: ModuleLoader reads plain bytes; E3: byte 0 of sample is protobuf tag 0x12 | A different writer version could add a header: unchecked. |

Evidence for the weight-file layout is source-only (E1/E5 by upstream code, not checked on bytes).

## Open questions / next session
- Decode the sample with the shipped schema (E5) and check the per-module/tensor sizes tile; read the first `global_storage` tensor and check `size` product x element size equals `float_data` length, endianness.
- Get a weight-file pair (`module` + `weight` in nnframes_keras, or generate with `saveModel(path, weightPath)`) and check magic `00 00 0E 89`, dtype ids and MD5 length.
- Confirm Scala `Enumeration` ids for `BigDLDataType` on a real weight file (they differ from proto `DataType`).
- Samples across versions (v0.3..v2.x) to see whether the proto changed, when fields 17-23 appeared, and which `moduleType`s exist (Keras-style and quantized modules).
- Read https://bigdl.readthedocs.io/ for the documented save/load formats (not fetched in this pass); the `ident/extensions.py` note about ONNX/Keras/TensorFlow exports describes converters, not this file.
- How shared modules (`id`) and shared tensors (`BigDLTensor.id`, `storage.id`) appear when a module is referenced twice.
- Probe false-positive test against sentencepiece `.model` files and other `.model` protobufs.

## Test vectors
bigdl_lenet.model (91840 B, sha256 above): 12 top-level sub-modules, root moduleType `com.intel.analytics.bigdl.nn.StaticGraph`, version `0.5.0`, global_storage entry at 0x1087 (4231) of 87580 bytes, root `id` 1847431070. Tensor count, op count and coverage: not yet measured.
