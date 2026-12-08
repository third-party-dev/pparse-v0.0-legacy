# FORMAT: paddle (Baidu PaddlePaddle)

Status: identified   Updated: 2026-12-04
(identified = sources read, plus a head/tail fingerprint check on small public samples; nothing beyond the first/last 4 KiB confirmed on bytes)
Blocked: none (Paddle Lite legacy naive-buffer `.nb` layout not read (Paddle-Lite `naive_buffer/` sources not fetched); PIR JSON has no weights inside; `.pbtxt` needs `pparse-cont: protobuf-text` = TASK-18.2)
Producer(s): PaddlePaddle (`paddle.static.save_inference_model`, `paddle.jit.save`, `paddle.save`); Paddle Lite `opt` / `paddle_lite_opt`
Extensions: `.pdmodel`, `.pdiparams`, `.pdiparams.info`, `.pdparams`, `.pdopt`, `.json` (PIR), `__model__`, `__params__`, `model`, `params`, `.pbtxt`, `.nb`   Backlog: TASK-57

## Resolution: "paddle" is a family of five distinct file formats

TASK-57 and `ident/extensions.py` (`'paddle'`, exts line 618) treat Paddle as one format ("`.pdmodel` + `.pdiparams`"). From sources it is several
different on-disk formats that happen to be saved together. A pparse implementation should treat them as separate parsers/views plus one group:

| # | File(s) | What it really is | Existing pparse building block |
| --- | --- | --- | --- |
| P1 | `.pdmodel`, `__model__`, `model`, `.paddle`, text dump `.pbtxt` | Protobuf `paddle.framework.proto.ProgramDesc` (proto2); `.pbtxt` is the same message in text format | `lazy/protobuf` (+ TASK-18.2 for text) |
| P2 | `.pdiparams`, `__params__`, `params`, per-variable files, `paddle.save(..., use_binary_format=True)` | Concatenated "DenseTensor streams": fixed little-endian header + protobuf `TensorDesc` + raw data. No names in the combined file | none (new small layout; `TensorDesc` via `lazy/protobuf`) |
| P3 | `.pdparams`, `.pdopt`, `.pdiparams.info` | Python pickle (protocol 2 to 5) of a dict of numpy arrays plus bookkeeping keys | `lazy/pickle` |
| P4 | `.json` (Paddle >= 3.0 PIR programs, e.g. `inference.json`) | JSON document, `base_code.magic == "pir"`. Replaces P1 for the program part; weights stay in P2 | `lazy/json` |
| P5 | `.nb` (Paddle Lite) | Binary header + FlatBuffers `ProgramDesc` + params (3 sub-variants, see Versions) | `lazy/flatbuffers` (variants 1 and 2 only) |

Shared by all: the dtype enum `VarType.Type` (see Tensors). Related but not Paddle-specific: ONNX export via Paddle2ONNX (see FORMAT-onnx if/when written) and
other Chinese-framework siblings (MindSpore MindIR, not covered; see Open questions).

Inference-model directory layouts seen in sources (Netron tries these by name, `paddle.js` lines 170-280; Paddle writes them, `static_io.py` 593-594, `pir_io.py` 739-740):
- `<prefix>.pdmodel` + `<prefix>.pdiparams` (+ `<prefix>.pdiparams.info` from `paddle.jit.save`).
- PIR mode: `<prefix>.json` + `<prefix>.pdiparams`.
- legacy: `__model__` + `__params__` (or `model` + `params`), or `__model__` + one file per variable named after the variable (`separate_parameters`, `static_io.py:593-600`, `pir_io.py:765`).
- training checkpoints: `<prefix>.pdparams` + `<prefix>.pdopt` (+ `.pdmodel` from `paddle.static.save`, `static_io.py:1635`).

## Sources

Access date for all web sources: 2026-12-04. "Paddle develop" = `github.com/PaddlePaddle/Paddle` branch `develop` fetched raw on that date (commit SHA not recorded: GitHub API was rate-limited; re-pin in Phase B).

| Source | Kind | Covers | Notes |
| --- | --- | --- | --- |
| Netron `source/paddle.js` (local, commit dd82f5d, 2026-12-03), 1409 lines | RE reader (MIT, (c) Lutz Roeder) | match rules, P1/P2/P3/P4/P5 readers, `.pdmodel` <-> params pairing, dtype table `paddle.DataType` (894-923), PIR JSON reader `paddle.IR` (944-1400), Lite `NaiveBuffer` (757-842), `Utility.openTensorDesc` (864-892) | `source/paddle-metadata.json` holds op categories/attr defaults. Netron has a reader: yes |
| Netron `source/paddle-proto.js`, 1651 lines | generated decoder from `framework.proto` | exact field numbers of ProgramDesc/BlockDesc/VarDesc/OpDesc/VarType/TensorDesc | Version of proto = recent develop (has `DENSE_TENSOR`, `UINT16/32/64`) |
| Netron `source/paddle-schema.js`, 522 lines | generated decoder from Paddle Lite `framework.fbs` + param tables | Lite FlatBuffers tables: ProgramDesc (166), CombinedParamsDesc (193), ParamDesc (208) | |
| https://raw.githubusercontent.com/PaddlePaddle/Paddle/develop/paddle/fluid/framework/framework.proto (7236 B) | official schema, Apache-2.0 (header line 1: Copyright 2016 PaddlePaddle Authors) | `syntax = "proto2"`, `package paddle.framework.proto` (lines 14-15), all messages | Primary schema |
| .../paddle/fluid/framework/tensor_util.cc `TensorToStream` (lines 448-475) and .../paddle/phi/core/framework/dense_tensor_serialize.cc `SerializeToStream` (lines 21-48) | official source | exact P2 record layout: `u32 version=0`, `u64 lod_level`, per level `u64 byte_size + data`, then tensor part: `u32 version=0`, `i32 desc_size`, desc bytes, then data | Reader side in same files (dense_tensor_serialize.cc lines 72-120) |
| .../paddle/fluid/pir/serialize_deserialize/src/interface.cc (lines 23-65), include/schema.h (key `#define`s, lines 33-92), src/schema.cc (DialectIdMap, dialect ids 0-4) | official source | PIR JSON top-level keys (`base_code`, `program`, `magic`, `version`, `trainable`), compressed key names | Apache-2.0, (c) 2024. No JSON schema file published |
| .../python/paddle/static/io.py (lines 449, 593-594, 1221, 1635), .../python/paddle/static/pir_io.py (409, 739-740, 765), .../python/paddle/jit/api.py (905, 1455-1457), .../python/paddle/jit/translated_layer.py (35-38), .../python/paddle/jit/pir_translated_layer.py (30), .../python/paddle/framework/io.py (105, 207), .../python/paddle/framework/io_utils.py (239-293) | official source | file naming, **sorted-name parameter order** in `save_combine`, `.pdiparams.info` pickle protocol 2, `StructuredToParameterName@@` and `UnpackBigParamInfor@@` keys | |
| https://raw.githubusercontent.com/PaddlePaddle/Paddle-Lite/develop/lite/model_parser/model_parser.cc (lines 441-540, 722-760), .../lite/model_parser/flatbuffers/io.cc (lines 25-150), .../lite/model_parser/flatbuffers/framework.fbs | official source, Apache-2.0 (repo LICENSE) | `.nb` header table (lines 728-742), meta_version 0/1/2, params serializer | `framework.fbs` has no licence header (comment "Generated from framework.proto") |
| https://www.paddlepaddle.org.cn/ , https://github.com/PaddlePaddle/Paddle | vendor sites (links from ident) | docs | not read in detail |
| `ident/extensions.py` 617-630 | project seed | extension list | Identical to Netron's list (`view.js:7301`): `.pbtxt .txt .tar .tar.gz .json` are Netron "try me" extensions, not Paddle-owned. Missing: `.pdiparams.info`, `__params__`, `params`, `model` |
| Samples fetched for fingerprint (see Samples) | primary evidence | head/tail bytes | |

Netron reader: **yes** (`source/paddle.js`, `paddle-proto.js`, `paddle-schema.js`, `paddle-metadata.json`).

## Versions

| Format version | Where stated | Differences | Samples |
| --- | --- | --- | --- |
| P1 `ProgramDesc.version.version` (int64, field 4 -> `Version`, `framework.proto`) | Netron renders it as major*1_000_000 + minor*1000 + patch (`paddle.js:131-147`; unconfirmed meaning) | Schema is additive; `develop` renamed `LOD_TENSOR` -> `DENSE_TENSOR`, `lod_tensor` -> `dense_tensor` (field 3 unchanged) and added `UINT16/32/64`, `Scalar`, `AttrType` 16/17 - wire compatible (field numbers equal in Netron `paddle-proto.js`) | `inference.pdmodel` (OCR) |
| P1 `OpVersionMap` (field 5) | `framework.proto`; seen at file tail in sample (E1) | per-op version table | OCR sample tail |
| P2 per-record `version` u32 and `tensor_version` u32 | both written as constant 0 (`dense_tensor_serialize.cc:24`, `tensor_util.cc:459-460`) | no later version known in sources | OCR `.pdiparams` |
| P3 pickle protocol | `paddle.save(obj, path, protocol=...)`, default 5 in develop (`framework/io.py:105`), 4 in older releases (sample `emb.pdparams` begins `80 04 95`); `.pdiparams.info` uses protocol 2 (`jit/api.py:1457`; sample begins `80 02`) | protocol 2/3 splits arrays larger than ~2^30 bytes into slices (`UnpackBigParamInfor@@`, `io_utils.py:239-293`) | `emb.pdparams`, `paddle_example.pdopt` |
| P4 PIR JSON `base_code.version` | `interface.cc:51`; value = `pir_version` (develop default `DEVELOP_VERSION`, constants not located) | version-patch machinery on load (`interface.cc:87-100`, `src/patch_util.cc`) | `if_net.json` has `"version":1` |
| P5 Lite `.nb` meta_version 0 / 1 / 2 | `model_parser.cc` 478-487, 745-790 | 0 = naive buffer (non-FlatBuffers) combined file; 1 = FlatBuffers topology + `CombinedParamsDesc` FlatBuffers; 2 (default) = FlatBuffers topology + serialized per-param FlatBuffers | sample is none of these, see Samples |
| P5 legacy directory form `__model__.nb` + `param.nb` | `model_parser.cc:662,675` | deprecated "naive buffer" model_dir API; Netron reports "deprecated" (`paddle.js:804-808`) | `lite_naive_model_opt.nb.tar.gz` |

## Samples

Nothing local: `find` over `tests/data` and `tests/labs` for `*.pdmodel *.pdiparams *.pdparams *.pdopt *.nb __model__ *paddle*` found nothing.

All below are from Netron's public test list (`test/models.json`, lines 5407-5510), downloaded 2026-12-04 into the scratchpad (`paddle-samples/`, total about 4.3 MB), only head/tail 4 KiB read. Licenses unknown (user-contributed attachments to Netron issues; PaddleOCR models are Apache-2.0 upstream, unconfirmed for this copy). Never uploaded.

| File | sha256 (first 16 hex) | Size | Version | Source | Produced by |
| --- | --- | --- | --- | --- | --- |
| `inference.pdmodel` | a520f4dd4270fd23 | 834719 | P1 | https://github.com/lutzroeder/netron/files/8748319/ch_ppocr_mobile_v2.0_det_infer.zip | PaddleOCR ch_ppocr_mobile_v2.0_det_infer (inference model export) |
| `inference.pdiparams` | 511d512db1dba99f | 2296317 | P2 | same zip | same |
| `inference.pdiparams.info` | de72f051b618e03d | 25128 | P3 (pickle proto 2) | same zip | `paddle.jit.save` |
| `emb.pdparams` | f4fdb0908b1c3af4 | 618 | P3 (pickle proto 4) | https://github.com/lutzroeder/netron/files/8882903/emb.pdparams.zip | `paddle.save(Embedding.state_dict())` (matches the `emb.pdparams` example in `framework/io.py`) |
| `paddle_example.pdmodel` / `.pdopt` / `.pdparams` | 27e7ff7e4772f969 / c3d343d108eb32b2 / fc66c0d063c33fc1 | 90512 / 363 / 2122205 | P1 / P3 / P3 | https://github.com/lutzroeder/netron/files/8548969/paddle_example.zip | `paddle.static.save` |
| `if_net.json` | deb96dbb262b5005 | 4662 | P4 (version 1) | https://github.com/user-attachments/files/18105171/if_net.json | PIR program with control flow (Netron issue 1407) |
| `empty_list.json` | 41d6e1fea620d056 | 10559 | P4 | https://github.com/user-attachments/files/18213718/empty_list.json | same issue |
| `__model__.nb` / `param.nb` | 2eea6c152c5011ff / 827ac0e177e1e94c | 4583 / 200084 | P5 legacy naive buffer | https://github.com/lutzroeder/netron/files/7084134/lite_naive_model_opt.nb.tar.gz | Paddle Lite opt (old) |

Other public ones listed by Netron (not downloaded): `ir_model.json`, `for_net.json`, `model_pylayer.json` (PIR), `assign.pbtxt`, `fluid.pbtxt` (text ProgramDesc), `adam.pdopt`, `critic.pdparams`, `EDVR_M_wo_tsa_SRx4.pdparams`.
Small samples can be generated with the Paddle CPU wheel (`paddle.jit.save` or `paddle.static.save_inference_model` on a 2-layer net) as an out-of-tree oracle (SKILL section 5); do not add Paddle to pparse.

## Schema and family

- Schema: **official**. P1/P2 descriptor: `framework.proto`, proto2, Apache-2.0, shippable with licence header kept (like `onnx.pb`, `om.pb` in `data/proto/`). P5: `framework.fbs` (+ param tables) from Paddle-Lite (Apache-2.0 repo; the `.fbs` file itself has no header) - shippable under repo licence, confirm. P4 PIR JSON: none (key names only in `schema.h`; structure from source and samples). P3: none needed (pickle).
- Netron reader: yes (`source/paddle.js`).
- Family (SKILL section 4): "Protobuf graph (+ weights inside or beside)" for P1+P2 (weights beside, unnamed); P3 "Zip of pickles" is a poor fit, use `none(pickle dict of numpy arrays)`; P4 `none(JSON program)`; P5 "FlatBuffers" (variants 1-2). Overall: Protobuf graph + companion-file set.
- Parsers to copy: `lazy/protobuf` (ONNX, om `ModelDef`) for P1; `lazy/pickle` for P3; `lazy/json` for P4; `lazy/flatbuffers` for P5; scanner `Claim` / safetensors.index pattern (`lib/identify.py`) for the group. There is no existing `lazy/paddle/` or `view/paddle.py`. TASK-57's draft plan (Implementation Plan section of the task) already breaks this down; this doc adds the source citations below and the corrections listed under Inferences.

## Identification

Candidates (all from sources; fingerprint results in Inferences):

- P1 `ProgramDesc`: no magic. First tag `0a` (field 1 `blocks`, LEN) at offset 0 (Netron: `tags.get(1) === 2`, `paddle.js:14-17`), then inside the first block `08 <idx>` and `10 <parent_idx>` (`BlockDesc` fields 1,2, `paddle-proto.js:1371+`). Names: `.pdmodel`, `__model__`, `.__model__`, `.paddle` (Netron). Text: `.pbtxt`/`.txt` containing a `blocks` key.
- P2 DenseTensor stream: first 16 bytes all zero for the common no-LoD case (`u32 version`, `u64 lod_level`, `u32 tensor_version` all 0), then `i32 desc_size` (small, 4 in the sample) and a protobuf `TensorDesc` starting `08 <data_type>`. Netron's test: `stream.length > 16 && first 16 bytes == 0` (`paddle.js:27-29`). It assumes lod_level == 0 and reads exactly 16 + 4 bytes (`openTensorDesc`, `paddle.js:864-870`); a real probe must also accept lod_level > 0. A combined file is a plain concatenation of records, no record count, no index, no names. Also found as zip/tar of such files (Netron `paddle.Entries`, `paddle.js:631-662`: more than 2 entries, each starting with 16 zero bytes).
- P3 pickle: `80 02/03/04/05` opcode PROTO; top-level dict with numpy `ndarray` values (or `(name, ndarray)` tuples) and a `StructuredToParameterName@@` key (`paddle.js:686-755`; writer `framework/io.py:207`). Distinct from P1/P2 by the PROTO byte.
- P4 PIR JSON: whole file is one JSON object, first key `base_code` containing `"magic":"pir"` (`interface.cc:51,86`; Netron requires `obj.base_code && obj.program`, `paddle.js:43`). Key order in samples: `base_code` first (E1, `if_net.json` head).
- P5 `.nb`: bytes 0-1 `meta_version` u16 in {0,1,2}; for v1/v2 bytes 2-17 `opt_version` char[16] (e.g. starts `v2.`); then u64 topo_size and FlatBuffers `ProgramDesc` (`model_parser.cc:728-742`). Netron heuristics (`paddle.js:757-775`): byte0 <= 2 and byte1 == 0. The legacy `__model__.nb`/`param.nb` pair has no such header (sample bytes: `01 00 00 00 00 00 00 00 ...`).
- Cheap structural checks (<= 4 KiB): P2: `u32==0`, `u64 lod<=8`, `u32==0`, `0<desc_size<=4096`, desc begins `08` and the data_type value is a known `VarType.Type`; `numel*itemsize` fits. P1: first tag 0x0a and length varint consistent with file size (sample: 4-byte header `0a ae f4 32` = 834094 B block, file 834719 B).
- Distinguish from: ONNX (also protobuf, field 1 is `ir_version` varint `08`, not `0a`), TensorFlow `.pb`, Caffe (`.prototxt`), MindIR (protobuf), PyTorch pickles / zip (`.pth`, `.pt`), generic JSON (P4 only if `base_code.magic=="pir"`), safetensors. `.pdparams` pickles can be confused with other pickles by content alone; the keys `StructuredToParameterName@@` and numpy `_reconstruct` are the discriminators. `.tar`/`.tar.gz`/`.txt`/`.json` extensions in `ident` are shared with many formats: use content probes only.
- Probe design: P1 `Rank.STRUCTURE` with extension; bare extension `Rank.EXTENSION`; P2 `Rank.STRUCTURE` by content regardless of name; P3 label by key names (pickle parse needed, weak signal = extension); P4 `Rank.STRUCTURE` on `"magic":"pir"` within the first 4 KiB; P5 `Rank.STRUCTURE` for meta v1/v2 (u16 and `v` + digits), `Rank.EXTENSION` for legacy. Weak signals: names `__model__`, `__params__`, `.pdiparams.info`.

## File map

Only what sources state; none of it walked end to end on a sample.

P2 record (repeat until EOF) - `tensor_util.cc:448-475`, `dense_tensor_serialize.cc:21-48` (confirmed in source; head chain of 15 records consistent in sample, see Inferences):

| Offset in record | Length | Name | Type | Evidence |
| --- | --- | --- | --- | --- |
| 0 | 4 | version (=0) | u32 LE | E5 source, E1 sample |
| 4 | 8 | lod_level | u64 LE | source; sample 0 |
| 12 | per level: 8 + byte_size | lod levels: `u64 byte_size` + data (element = `size_t`, 8 bytes unconfirmed) | | source |
| next | 4 | tensor version (=0) | u32 | source |
| next | 4 | desc_size | i32 | source |
| next | desc_size | `VarType.TensorDesc` protobuf: `data_type`=1 (enum varint), `dims`=2 (repeated int64, unpacked in sample: `10 18`) | | source + sample |
| next | numel * sizeof(dtype) | raw data, host-endian (LE on all producers seen) | | source (`tensor_util.cc:476+`, not quoted) |

P1: ProgramDesc fields: `blocks`=1 (repeated BlockDesc), `version`=4, `op_version_map`=5 (2,3 reserved). BlockDesc: `idx`=1, `parent_idx`=2 (int32; -1 is written as a 10-byte varint, sample head `10 ff ff ff ff ff ff ff ff ff 01`), `vars`=3, `ops`=4, `forward_block_idx`=5 (default -1). VarDesc: `name`=1, `type`=2, `persistable`=3, `need_check_feed`=4, `is_parameter`=5, `stop_gradient`=6, `attrs`=7. OpDesc: `inputs`=1, `outputs`=2, `type`=3, `attrs`=4, `is_target`=5; `OpDesc.Var`: `parameter`=1, `arguments`=2. Source: `framework.proto`, cross-checked for the message/case numbers in Netron `paddle-proto.js` (1193-1230, 1371-1400, 1597-1625). Full OpDesc.Attr table is in the schema; not repeated here.

P5 `.nb` meta_version 2 (source `model_parser.cc:486-516`, `flatbuffers/io.cc:25-150`; Netron `paddle.js:800-842` agrees):

| Offset | Length | Name | Type |
| --- | --- | --- | --- |
| 0 | 2 | meta_version (=2) | u16 |
| 2 | 16 | opt_version string | char[16] |
| 18 | 8 | topo_size | u64 |
| 26 | topo_size | FlatBuffers `ProgramDesc` | |
| next | 2 | params version (=0) | u16 |
| next | 2 | meta_size (written 0) | u16 |
| next | 2 | header_size (=6 as written) | u16 |
| next | 2 | params_size (number of params) | u16 |
| next | 4 | max_tensor_size | u32 |
| then per param | 4 + 4 + (total_size - offset) | `total_size` u32, `offset` u32 (=4 as written), FlatBuffers `ParamDesc` (name, dim, data_type, data) | |

meta_version 1 differs: after the topology, one FlatBuffers `CombinedParamsDesc` (`model_parser.cc:518-523`). Param order = `std::set<string>` of unique param names (sorted) (`model_parser.cc:508-515`).

P4 PIR JSON (source `interface.cc`, `schema.h`; sample `if_net.json` head, E1): top level `{"base_code":{"magic":"pir","trainable":bool,"version":int},"program":{"regions":[{"#":"region_0","blocks":[{"#":"block_0","args":[],"ops":[...]}]}]}}`. Op keys: `#` (op name, dialect id compressed: 0 builtin, 1 pd_op, 2 cf, 3 custom_op, 4 pd_dist, `p` = parameter op; `schema.cc` DialectIdMap, Netron `getCompressOp` `paddle.js:1258-1271`), `I` operands, `O` results (`%` value id, `TT` type with `#` e.g. `0.t_dtensor` and `D` = [dtype, dims, layout, ...]), `A` attributes (`N` name, `AT` {`#` type, `D` data}), `OA` result attrs, `DA`, `QA`, nested `regions` (control flow). A `p` op carries attributes (is_distributed, is_parameter, need_clip, name) in positional order (Netron `getAttr`, `paddle.js:1282-1300`; unconfirmed).

## Structures

Not covered in breadth pass beyond the File map above. Pointers: `framework.proto` (P1/P2 descriptor, authoritative), `framework.fbs` + Netron `paddle-schema.js` (P5), Netron `paddle.IR` (P4 de-compression of keys).

## Tensors

- Metadata: P1 `VarDesc` -> `VarType.dense_tensor.tensor` (`TensorDesc`: `data_type`=1, `dims`=2 with -1 = dynamic) for graph variables; P2 per record `TensorDesc` (same message); P3 numpy dtype/shape in the pickle stream; P4 `TT.D` = [dtype, dims, layout, ...]; P5 FlatBuffers `ParamDesc`.
- Data: P2 inline right after the descriptor, offset computable only by walking records (no index), length = numel * itemsize. P3 inline in the pickle as numpy `_reconstruct` + `BUILD` bytes. P1/P4 hold none (P4 pairs with P2 `.pdiparams`). P5 inline per param (`ParamDesc.variable.data`).
- **Name mapping (P2 has no names)**: `.pdiparams` records are the persistable, non-RAW variables of the saved program **sorted by name** (`static/io.py:449` for `_serialize_persistables`, `static/io.py:1221` for `save_vars`, `static/pir_io.py:409` for PIR; `save_combine` writes them in that order, `paddle_lite model_parser.cc:508` also uses a sorted set). Netron instead pairs against the persistable variables that appear as op inputs, sorted (`paddle.js:148-168`, then `mapParams` (179-186) shifts names in order) and silently falls back to index names `0,1,...` on any failure (`paddle.js:197-210`). The two rules differ when a persistable variable is not used as an op input (e.g. unused or feed/fetch-related); the dtype/dims check in the TASK-57 plan covers it. TASK-57's draft D3 matches the source rule (confirmed here).
- dtype enum `VarType.Type` (`framework.proto`, `paddle-proto.js:913-950`): BOOL 0, INT16 1, INT32 2, INT64 3, FP16 4, FP32 5, FP64 6, SIZE_T 19, UINT8 20, INT8 21, BF16 22, COMPLEX64 23, COMPLEX128 24, FP8_E4M3FN 32, FP8_E5M2 33, UINT16 36, UINT32 37, UINT64 38; non-tensor variable kinds in the same enum: DENSE_TENSOR 7, SELECTED_ROWS 8, FEED_MINIBATCH 9, FETCH_LIST 10, STEP_SCOPES 11, LOD_RANK_TABLE 12, DENSE_TENSOR_ARRAY 13, PLACE_LIST 14, READER 15, RAW 17, TUPLE 18, STRING 25, STRINGS 26, VOCAB 27, FEED_LIST 28, PSTRING 29, SPARSE_COO 30, SPARSE_CSR 31. Netron's `openTensorDesc` handles only BOOL, FP16, FP32, FP64, INT8, INT16, INT32, INT64, UINT8 (`paddle.js:876-889`) and throws on others; the C++ side writes any `phi::DataType`. Mapping to the pparse dtype registry (decision-2): F32, F16, BF16, F64, I8/I16/I32/I64, U8/U16/U32/U64, BOOL, complex64/128, FP8 e4m3fn / e5m2 (the registry needs to have these; no quantised block layouts exist in Paddle itself, quantisation is represented as int8 tensors plus scale ops/attrs in the program).
- P4 dtype names are strings (`int32`, `float32`, ... via `getType`, `paddle.js:1231-1256`); P3 uses numpy dtype strings.
- Fortran order / strides: P2 writes contiguous data (`tensor_util.cc:455-457` `Trans2Contiguous`). P3 numpy arrays carry their own order flag.

## Graph

- P1: `blocks[i].ops[j]` with `type` string, `inputs`/`outputs` = list of {parameter slot name, argument variable names}, `attrs` typed by `AttrType`. Edges are by variable **name** (strings), no indices. Inputs/outputs of the whole program are the ops `feed` and `fetch` with attribute `col` (Netron `paddle.js:355-373`; variable types `FEED_MINIBATCH`, `FETCH_LIST`). Variable names can be reused (SSA is not guaranteed): Netron renames repeated outputs (`paddle.js:316-330`). Persistable vars are initialisers/parameters. Sub-blocks: `Attr.block_idx` / `blocks_idx` (control-flow ops such as `while`/`conditional_block`) refer to other blocks by index; `parent_idx` links blocks (`framework.proto`).
- P4: `program.regions[].blocks[].ops[]`; ops nest `regions` (control flow, dialect `cf`/`pd_op.if`/`while`; samples `if_net.json`, `for_net.json`). Edges are numeric value ids `%`, with `I` = operand value ids and `O` = results carrying their types. Parameters appear as `p` ops (name, persistable flags) whose data lives in `.pdiparams`.
- P5: FlatBuffers `ProgramDesc.blocks[].ops` with the same message shape as P1 (`paddle-schema.js:44-135`).
- Decision-3 note: multiple blocks per program (P1) and nested regions (P4) are real; Graph view must support subgraphs by index/containment and name-based edges.

## Provenance metadata

- P1: `ProgramDesc.version.version` (Paddle IR version int), `op_version_map` (per-op version). No producer string.
- P3 `.pdiparams.info`: `{param_name: {"structured_name": ...}}` (`jit/api.py:1438-1457`; sample head `{'conv1_weights': {'structured_name': 'backbone...'`) and `StructuredToParameterName@@` in `.pdparams` (`framework/io.py:207`: maps structured key to parameter name).
- P4: `base_code.version`, `base_code.trainable`; op results carry `OA` flags (persistable, stop_gradient, ...).
- P5: 16-byte `opt_version` (lite version of the `opt` tool, `model_parser.cc:731`).

## Companion files and dependencies

- P1 `.pdmodel` + P2 `.pdiparams` (same stem) is the main pair; P4 `.json` + `.pdiparams`; legacy `__model__` + `__params__` / `params` / per-variable files; `.pdparams`/`.pdopt` alongside `.pdmodel` for `paddle.static.save` (Netron `paddle.js:197-280` tries `.pdiparams`, then `.pdparams` (+`.pdopt`), then `.pdopt`, then per-variable files). `.pdiparams.info` optional. Group parser/claim pattern (safetensors.index) fits; TASK-57 plan section 6.3.
- Container parsers: pickle, protobuf (binary), JSON, FlatBuffers, zip, tar exist in `lazy/`. Missing: protobuf text (`.pbtxt`) -> **TASK-18.2** (updated with a Paddle note). No new `pparse-cont` task needed. `.pdparams` protocol 5 pickles may use out-of-band buffers: not seen in sources (open question).
- Netron treats a zip/tar of >2 entries each starting with 16 zero bytes as a "Paddle weights" set (`paddle.Entries`): per-variable files archived.

## Schemas

Not shipped yet. Candidates for `src/thirdparty/pparse/data/`: `proto/paddle_framework.proto` (+ compiled `.pb`) from Paddle `framework.proto`, Apache-2.0 header kept; Paddle Lite `framework.fbs` (+ param tables) for P5. Version pin to decide in Phase B (develop vs the latest release tag still carrying the file; develop has `DENSE_TENSOR` rename).

## Inferences

Fingerprint check on public samples (head/tail 4 KiB only, SKILL section 2 optional check; samples listed above):

| Claim | Evidence | Level | Counter-evidence checked |
| --- | --- | --- | --- |
| `inference.pdmodel` is a protobuf ProgramDesc: offset 0 `0a ae f4 32` (field 1 LEN, len 834094), then `08 00` (idx 0) `10 ff*9 01` (parent_idx -1); tail is `op_version_map` entries (`...momentum`, `conv3d`); 4 + 834094 < file size 834719 | consistent with `framework.proto` | E1 (head+tail only; whole-file tiling not walked) | not ONNX (ONNX field 1 is varint `08`) |
| `inference.pdiparams` is a DenseTensor stream: 16 zero bytes, `04 00 00 00`, desc `08 05 10 18` (FP32, dims [24]), then 96 data bytes; chain of the first 15 records parses within the first 4 KiB (24x9 floats, [1], [96]x4, [96,1,3,3]) with each next record starting exactly after `data` | matches source layout | E3 locally (redundancy: each record's end predicts the next record's zero header); not verified to EOF | tail 32 bytes are float data; no trailer |
| `.pdiparams.info` and `.pdparams`/`.pdopt` are pickles: `80 02 7d 71 00` (protocol 2 dict), `80 04 95` (protocol 4), `numpy.core.multiarray._reconstruct`, tail `StructuredToParameterName@@` -> `{...}` | `jit/api.py:1457`, `framework/io.py:207` | E1/E3 (structure plus key names match source) | |
| `if_net.json` is PIR: starts `{"base_code":{"magic":"pir","trainable":true,"version":1},"program":{"regions":[{"#":"region_0","blocks":[{"#":"block_0","args":[],"ops":[{"#":"1.data",...` ; `empty_list.json` is pretty-printed (`readable=True` writer path, `interface.cc:56-60`) | `interface.cc:51` | E3 (whole head matches writer) | key order in file equals writer order |
| `lite_naive_model_opt.nb/{__model__.nb,param.nb}` are the legacy naive-buffer (non-FlatBuffers) pair: no `meta_version`/`v` header; `param.nb` begins `u64 1`, `u64 8`, `fc_0.w_0` (one named 8-char param, E1) | Netron treats as deprecated (`paddle.js:804-808`) | E1 | Not meta_version 1 or 2 layout (no 16-byte `v...` string) |

TASK-57 draft plan checks against sources: sorted-name order (confirmed, see Tensors); PIR marker `base_code.magic == "pir"` (confirmed, `interface.cc:51,86`; the plan's "candidate" is correct); `.pdiparams.info` = pickle protocol 2 (confirmed); `UnpackBigParamInfor@@` for protocol 2/3 (confirmed, `io_utils.py:239-293`); element sizes in the plan omit UINT16/32/64 (develop enum values 36-38). The plan's "`.nb` out of scope" is correct for the legacy variant; variants 1 and 2 are FlatBuffers and an `.nb` reader would be small (header table above).

## Open questions / next session

- Pin a Paddle release and framework.proto version; confirm `ProgramDesc.version` encoding (major*1e6+...) on a sample (Netron `paddle.js:131-147` states it, unconfirmed).
- P2: confirm LoD element width (8 bytes?) with a sample that has `lod_level > 0` (selected rows, sequence models); confirm all-records tiling to EOF on `inference.pdiparams` (Phase B, full walk) and that the mapping rule (sorted persistable non-RAW vars) reproduces the sample's names from the paired `.pdmodel`; compare against Netron's op-input-only rule.
- P2 `SELECTED_ROWS` and non-DenseTensor variables saved by `save_combine`? (Different stream layout, not found in the sources read.)
- P4: get structure of `p` (parameter) ops and tensor type `D` fields from `inference.json` with `.pdiparams` (the sample `ir_model.json`/`if_net.json` have no parameters or weights); `DEVELOP_VERSION`/`RELEASE_VERSION` constants and meaning of version numbers; whether large PIR JSON need streaming (`lazy/json` capacity).
- P5: no samples of meta_version 1/2 `.nb` fetched (the only public one is the legacy pair); verify header offsets on a real `.nb` from Paddle Lite `opt`; decode legacy naive-buffer layout if worth it (needs Paddle-Lite `naive_buffer/` sources, not read); the `.nb` with `__model__.nb`/`param.nb` inside a directory named `*.nb` (tar of a directory) confuses extension-based claims.
- `.pdstates` (listed under pickle in ident), `.meta` (`INFER_PROPERTY_SUFFIX`, `translated_layer.py:38`) and `.paddle` (Netron extension) are not understood; `.pdopt` content layout (LR_Scheduler, master_weights) only from the plan.
- Pickle protocol 5 out-of-band buffers and numpy 2 module paths (`numpy._core`) in newer `.pdparams` unverified.
- Sibling Chinese-framework formats without tasks: MindSpore MindIR / ckpt (named only); Paddle2ONNX output is plain ONNX.

## Test vectors

Not covered in breadth pass. Seed facts for Phase B, all E1/E3 head/tail-only: `inference.pdiparams` first record at offset 0, FP32 dims [24], data at 0x18..0x78, second record at 120 (0x78); `inference.pdmodel` block 0 length 834094 starting at offset 4; `emb.pdparams` protocol-4 pickle with `weight` ndarray and `StructuredToParameterName@@`; `if_net.json` `base_code.version == 1`.

Priority note: Phase A: status=identified schema=official netron=yes samples=public blockers=none family=Protobuf graph (+ weights inside or beside) effort=M
