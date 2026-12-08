# FORMAT: rknn

Status: identified   Updated: 2026-12-04
(identified = outer header and inner FlatBuffers identifier checked on the first/last 4 KiB of one public sample; nothing else confirmed on bytes)
Blocked: none for plaintext RKNN v2 files; encrypted variants (`CYPTRKNN`, RKCE) are opaque by design (TASK-8 territory)
Producer(s): RKNN-Toolkit2 (v1.x-v2.5.0, `rknn.export_rknn()`), legacy RKNN-Toolkit (v1, RK1808/RV1109/RV1126/RK3399Pro)        Extensions: .rknn (plus .nb for legacy OpenVX NBG, see below)        Backlog: TASK-59

Identity resolution: "RKNN" here is the Rockchip NPU deployment model written by
RKNN-Toolkit2 and loaded by the RKNPU2 runtime (`rknn_init`). ".rknpu" (named in the
assignment) is **not a file format**: RKNPU is the name of the NPU, its kernel driver
and the `rknpu2` runtime repo; no `.rknpu` extension was found in any source (web
search 2026-12-04). LLM models for the same NPU use `.rkllm` (RKNN-LLM SDK), a
separate format with no task (see Open questions).

## What already exists in pparse, and what this doc adds

- `src/thirdparty/pparse/data/fbs/rknn/schema.fbs` (+ `schema.bfbs`, rendered
  `schema.json`, `build.sh`; git: 198723b, 803e6e7): a hand-reverse-engineered
  FlatBuffers schema for the **inner** model buffer (`Root` with 22 fields, graph
  `root_f2`, tensors `root_f2_f0`, nodes `root_f2_f1`). Its comments show it was
  built against rknn-toolkit Python objects (`rknn_base.inputs_meta`, end of file).
- No `lazy/rknn`, no `view/rknn.py`, no notes under `docs/notes/`. The
  `lazy/flatbuffers` probe knows only `TFL3` and `.mnn`
  (`lazy/flatbuffers/__init__.py:219-232`), so the RKNN schema is never selected.
- The schema has **no `file_identifier`** and describes only the inner buffer.

This doc adds: (1) the **outer container** (64-byte header, u64 data size, trailing
u64-length JSON graph) that wraps the FlatBuffer, with Netron's layout checked on a
public sample (the shipped schema cannot be applied at offset 0); (2) the inner
buffer's `RKNN` file identifier at data+4; (3) a field-by-field cross-check of the
pparse schema against Netron's independent schema (names, and several
width/type disagreements); (4) the other signatures (`RKNX`, `CYPTRKNN`, `VPMN`)
and the encryption story; (5) dtype enums (file vs. runtime API differ).

## Sources

All accessed 2026-12-04.

| Source | Kind | Covers | Notes |
| --- | --- | --- | --- |
| Netron `source/rknn.js` (local checkout dd82f5d) | RE with evidence | outer container read (`:498-555`), signatures (`:557-590`), flatbuffers/rknx/openvx/json model mapping, file dtype table (`:213`), OpenVX NBG header (`:628-663`) | MIT. Primary layout source. |
| Netron `source/rknn-schema.js` (dd82f5d) | RE with evidence | compiled inner schema: `rknn.Model/Graph/Node/Tensor` (`:6-121`), `rknx.*` (`:123-258`); identifier `RKNN` (`:8-10`) | MIT. Field names partial (`var1`...). |
| Netron `source/view.js:7306` | RE | registration: exts `.rknn .nb .onnx .json .bin /^model$/`, magics `^RKNN`, `^VPMN`, `^....RKNN` | source of pparse `ident/extensions.py:670-683` |
| pparse `data/fbs/rknn/schema.fbs` | RE (in-house) | inner FlatBuffer, 22 root fields | no license header; ours |
| airockchip/rknn-toolkit2 `rknpu2/runtime/Linux/librknn_api/include/rknn_api.h` (master, raw) https://github.com/airockchip/rknn-toolkit2 | official (runtime API, not file layout) | runtime dtype enum (`:173-186`), qnt types (`:212-216`), layouts NCHW/NHWC/NC1HWC2 (`:233-261`), decryption errors (`:111-113`), RKKE key envelope / RKCE encrypted models (`:443-465`) | "RKNN SDK License" (proprietary, redistribution restricted). Facts only; do not ship. |
| airockchip/rknn-toolkit2 `README.md`, `CHANGELOG.md` | official | versions (latest v2.5.0; "Update RKNN model encryption", `mini_rknn` conversion) | same license |
| HF `csukuangfj/sherpa-onnx-rknn-models` | sample host | small public `.rknn` files (silero-vad, 1.4-2.4 MB, per-SoC) | repo has no license tag |

No public spec of the file layout exists; no third-party RE write-up was found
(web searches 2026-12-04).

## Versions

| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| outer u64 `version` low byte <= 1 | unknown (older toolkits) | no 40-byte reserved block after `data_size` (Netron `rknn.js:514-516`), unconfirmed | none seen |
| outer `version` = 6 | RKNN-Toolkit2 2.1.0 (JSON `"version":"2.1.0+708089d1"`) | 40-byte zero block at 0x18 | silero-vad-v4-rk3566.rknn |
| outer `version >> 8 == 0x10` | unknown | accepted by Netron (`rknn.js:510`); meaning unknown | none |
| `CYPTRKNN` | toolkit encryption (`export_encrypted_rknn_model`, per CSDN API copy, unconfirmed) | encrypted payload; Netron refuses (`rknn.js:546-548`) | none |
| RKCE / RKKE envelope | runtime with `rknn_init_extend.user_key` (rknn_api.h:443-465), toolkit v2.5.0 "Update RKNN model encryption" | new encryption scheme; magic not known | none |
| `RKNX` + `RKNX_SUB` | unknown producer; Netron labels it "RKNN3", has `llm_config` (`rknn.js:83`, `rknn-schema.js:165-183`) | separate header FlatBuffer at 0x50 and model FlatBuffer after `RKNX_SUB` + 0x58 | none |
| OpenVX NBG `VPMN` (`.nb`) | legacy RKNN-Toolkit v1 (RK1808 etc.), inside or standalone | non-FlatBuffers binary graph; Netron reads node table only (`rknn.js:628-663`) | none |
| bare FlatBuffer (`....RKNN`) | RKNN-Toolkit-Lite / runtime-only? Netron "RKNN Lite" (`rknn.js:68`) | no outer header | none |

## Samples

| File | sha256 | Size | Version | Source | License | Produced by |
| --- | --- | --- | --- | --- | --- | --- |
| vad/silero-vad-v4-rk3566.rknn | LFS oid prefix 00cbb6dd2564e814 (full oid in HF tree API) | 1,403,693 | outer v6, toolkit 2.1.0 | https://huggingface.co/csukuangfj/sherpa-onnx-rknn-models | none stated on repo (silero-vad upstream is MIT, unconfirmed) | RKNN-Toolkit2 2.1.0 from ONNX |
| same repo: rk3568/rk3562/rk3588/rk3576 variants | - | 1.4-2.4 MB | per-SoC | same | same | same; good for target-diff (E2) |

Only first/last 4 KiB were read (HTTP Range), in the scratchpad; nothing local in
`tests/data`/`tests/labs`. Producer for tiny samples: RKNN-Toolkit2 `rknn.config(target_platform=...)`,
`load_onnx`, `build(do_quantization=False)`, `export_rknn` (x86_64 Linux wheel, proprietary).
Larger public samples: many `happyme531/*-RKNN2` HF repos (100-250 MB; do not download).

## Schema and family

- Schema: unofficial only. Two independent RE schemas: Netron `rknn-schema.js`
  (MIT, compiled JS, no `.fbs`) and pparse `data/fbs/rknn/schema.fbs` (in-house, shippable,
  already shipped). No official schema; the RKNN SDK License forbids treating the
  toolkit as a source to ship.
- Netron reader: yes (`source/rknn.js`, `source/rknn-schema.js`, `rknn-metadata.json`).
- Family (§4 catalog): none(header + FlatBuffers + JSON trailer). A small fixed
  header wrapping a FlatBuffers model (identifier `RKNN` at +4) followed by a
  u64-length-prefixed JSON graph. Parser to copy: `lazy/flatbuffers` with the existing
  `data/fbs/rknn/schema.json` for the payload, a small outer state (like
  `lazy/safetensors` for the length-prefixed parts) and `lazy/json` for the trailer.
  No new container type needed.

## Identification

- Magic: `RKNN` at 0 (outer container), then u32 at 4 = 0 on the sample (Netron
  skips 8 bytes, `rknn.js:508`). E4 on one sample (see Inferences).
- Inner payload magic: FlatBuffers identifier `RKNN` at data+4 (`rknn.js:577-581`,
  `rknn-schema.js:8-10`); on the sample at 0x44. Alternatively `VPMN` at data+0 (OpenVX NBG).
- Other whole-file signatures (Netron `rknn.js:557-590`): `RKNX` at 0, `CYPTRKNN` at 0
  (encrypted), `....RKNN` (bare FlatBuffer), `VPMN` at 0 (bare NBG), or a JSON
  object with `version`, `nodes[]`, `network_platform` (`rknn.js:482-487`).
- Cheap checks (head 4 KiB + tail 4 KiB): u64 `version` at 8 (`(v>>8) in {0,0x10}`);
  u64 `data_size` at 16; header length 0x40 if `(v & 0xff) > 1` else 0x18;
  `header_len + data_size + 8 + json_size == file_size` with u64 `json_size` read
  at `header_len + data_size` (tail window for files whose JSON is < ~4 KiB); first
  byte after it is `{`.
- Distinguish from: other FlatBuffers (TFLite `TFL3`, ArmNN `ARMN`, etc.: those
  have the identifier at 4 of the file, RKNN containers at 0x44); Paddle-Lite `.nb`
  and other `.nb`/`.json`/`.bin`/`.onnx` claimants (ident lists them for RKNN only
  because Netron registers those names for its NBG/JSON paths: `.onnx` in particular
  is not an RKNN extension; correction to `ident/extensions.py:671`).
- Probe design: `Rank.MAGIC` for `RKNN`/`RKNX`/`CYPTRKNN` at 0; `Rank.STRUCTURE`
  when the size arithmetic above holds or for `....RKNN`; `VPMN` is `Rank.MAGIC`
  but low-information (4 bytes). Weak signals: `.rknn` suffix, `static_shape`/
  `dynamic_shape` strings near the head.

## File map

Plaintext RKNN v2 container (Netron `rknn.js:502-525`; checked on the sample, E4):

| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0x00 | 4 | magic `RKNN` | ASCII | rknn.js:560; sample | no |
| 0x04 | 4 | unknown (0 on sample) | - | skipped by Netron | no |
| 0x08 | 8 | version | u64 LE (6 on sample) | rknn.js:509 | no |
| 0x10 | 8 | data_size | u64 LE | rknn.js:513; tiles file | no |
| 0x18 | 40 | reserved (zeros on sample; present when `version&0xff > 1`) | opaque | rknn.js:514-516 | no |
| 0x40 | data_size | model payload: FlatBuffer (`RKNN` id) or OpenVX NBG | embedded:flatbuffers | rknn.js:517-524 | no |
| 0x40+data_size | 8 | json_size | u64 LE | rknn.js:519 | no |
| +8 | json_size | graph description JSON (connection, nodes, norm/const/virtual tensors, target_platform, version) | UTF-8 JSON | rknn.js:520; sample tail | no |

Weights location inside the FlatBuffer: not covered in breadth pass (pparse `Root.sections:[Section]`
id 20 is the candidate; Netron does not decode it).

## Structures

Cross-check of the inner FlatBuffer root table (vtable slot = 4 + 2*id). Netron names
from `rknn-schema.js:16-33`; pparse names from `schema.fbs` `table Root`.

| id | Netron | pparse | Agreement |
| --- | --- | --- | --- |
| 0 | `var1` int32 | `rknn_version` uint32 | width same |
| 1 | `format` string | `libname` string | name differs |
| 2 | `graphs` [Graph] | `f2_graph` [root_f2] | agree |
| 3 | `generator` string | `f3_json` string | name differs |
| 4 | `var2` [Type1] (tables) | `f4` uint8 (dummy) | pparse placeholder |
| 5,6 | int32 | uint8 dummies | pparse placeholder |
| 7 | `compiler` string | `compiler` | agree |
| 8 | `runtime` string | `target` | agree (type) |
| 9 | `source` string | `model_format` | agree (type) |
| 10 | `var5` bool | `model_version` uint8 | agree (width) |
| 11 | int32 | uint8 | pparse placeholder |
| 12,13 | `input_json`, `output_json` | `f12_unk`, `f13_unk` (comment: input/output json) | agree |
| 14-21 | absent | `f14_unk`..`config_data` (`names`, `sections`, `f16_unk` e.g. `dynamic_shape`) | pparse only |

The sample's root vtable is 0x30 bytes = 22 slots (head bytes at 0x48), matching
pparse's 22 fields, beyond Netron's 14 (E3 on one sample).
Tensor table disagreements (unconfirmed which is right): slot 16 Netron `Int8Array`
vs pparse `f6:string`; slots 20-26 Netron `Int8Array` vs pparse `[uint32]`
(pparse comments show float-like 4-byte values, i.e. probably scale/zero-point);
slots 30-38 Netron int32 scalars vs pparse mixed `u32/u8/[uint32]`. Node table:
slot 16 Netron `[Type3]` vs pparse `uint8` ("down graded", crashed pparse), slots
20/22 int32 vs `uint8`/`[uint8]`. Graph table agrees on slots 4-12
(tensors, nodes, inputs, outputs, `[Type2]` of three int arrays).

## Tensors

From sources only (unconfirmed): tensor table has `data_type` (int8, slot 4), `kind`
(slot 8; Netron treats kind 4/5 as constants, `rknn.js:218`), `shape` (slot 12),
`name` (slot 14), `size` (slot 28), `index` (slot 40). Data offset into the weight
blob is not decoded by Netron (initializer offset 0, `rknn.js:218`); not covered in
breadth pass. JSON trailer `const_tensor[].offset/size/dtype` gives offsets for the
legacy JSON form (`rknn.js:138-149`).

- **File dtype enum** (Netron `rknn.js:213`): 0 `?`, 1 float32, 2 uint8, 3 int8,
  4 uint16, 5 int16, 6 int32, 7 int64, 8 string, 9 bool, 10 float16, 11 float64,
  12 uint32, 13 uint64, 14 complex64, 15 complex128, 16 bfloat16. This is **not** the
  runtime enum: `rknn_api.h:173-186` has FLOAT32=0, FLOAT16, INT8, UINT8, INT16,
  UINT16, INT32, UINT32, INT64, BOOL, INT4, BFLOAT16.
- Quantization (runtime API): NONE, DFP (fractional length `fl`), AFFINE_ASYMMETRIC
  (`zp`, scale) (`rknn_api.h:212-216, 292-293`); INT4 weights exist (w4a8/w4a16 per
  CHANGELOG v2.5.0). Native layout NC1HWC2 (`rknn_api.h:235`).

## Graph

- FlatBuffer graph: nodes with `type` string, `name` string, `inputs`/`outputs` as
  int32 indices into the graph tensor table (`rknn-schema.js:49-64`,
  `rknn.js:352-377`); multiple graphs possible (`Model.graphs`).
- JSON trailer graph: `nodes[]` with `op` (`VSI_NN_OP_*`, `RKNN_OP_*`), `connection[]`
  edges (`left`, `node_id`, `right_node`/`right_tensor`), `graph[]` I/O bindings; an
  `RKNN_OP_NNBG` / `VSI_NN_OP_NBG` node stands for the whole compiled FlatBuffer/NBG
  payload (`rknn.js:294-302`), i.e. the JSON is the outer graph and the payload is a
  subgraph.
- Compiled NPU command streams: not covered in breadth pass (likely opaque).

## Provenance metadata

Sample JSON trailer: `version` "2.1.0+708089d1", `target_platform` ["rk3566"],
`ori_network_platform` "ONNX"; FlatBuffer strings `compiler`, `runtime`, `source`
(Netron), `static_shape` seen at 0x10C. RKNX header: `description`,
`compiler_version`, `toolkit_version`, `hardware.name` (`rknn-schema.js:123-152`).

## Companion files and dependencies

Single file. No new container types: FlatBuffers and JSON parsers exist. OpenVX NBG
(`VPMN`) is format-specific (header + node table per `rknn.js:628-663`), not a general
container. Encrypted files: opaque region, never decrypted (key envelope is user
supplied at runtime, `rknn_api.h:443-465`).

## Schemas

`data/fbs/rknn/schema.fbs` -> `schema.bfbs` -> `schema.json` via `build.sh`
(flatc + `../reflection.fbs`). Upstream version: none (RE). Phase B should add
`file_identifier "RKNN";` and reconcile with Netron's types above.

## Inferences

- Outer header layout (magic, u64 version, u64 data_size, 40-byte block, payload,
  u64 json_size, JSON) tiles the whole sample: 0x40 + 1,401,472 + 8 + 2,149 =
  1,403,693 = file size; JSON starts with `{"connection"` and ends the file. **E4**
  (silero-vad-v4-rk3566.rknn, first/last 4 KiB only).
- Payload is a FlatBuffer: root u32 = 0x38 at 0x40, identifier `RKNN` at 0x44,
  root table at 0x78 with soffset 0x30 -> vtable at 0x48, vtable size 0x30 (22
  fields), object size 0x58. **E3** (self-consistent offsets, one sample).
- Counter-evidence checked: none contradicting; only one producer version seen.

## Open questions / next session

- Meaning of u32 at 0x04 and of the 40-byte block at 0x18 (zero on the sample;
  maybe checksum/sign slot used by encrypted or signed models).
- Which version values exist (Netron accepts `v>>8 == 0x10`); get a toolkit v1.x and
  v2.5 sample.
- Where weight bytes live (pparse `Root.sections` id 20?) and how tensor offsets map.
- Tensor/node slot type disagreements between Netron and pparse (above).
- `CYPTRKNN` vs. RKCE: is RKCE a new magic? header fields readable in clear?
  Producer API name/signature (`export_encrypted_rknn_model`) unconfirmed.
- `RKNX` producer (RKNN3? RK182X/LLM) and `.rkllm` (RKNN-LLM) are siblings with
  no Backlog task; not created here.
- Bare `....RKNN` FlatBuffers files: which tool writes them.

## Test vectors

silero-vad-v4-rk3566.rknn: size 1,403,693; version 6; data_size 1,401,472 at 0x40;
FlatBuffer identifier `RKNN` at 0x44; json_size 2,149 at 0x1562C0. Tensor/op counts:
not covered in breadth pass.

Priority note: Phase A: status=identified schema=unofficial netron=yes samples=public blockers=encrypted family=none(header + FlatBuffers + JSON trailer) effort=M
