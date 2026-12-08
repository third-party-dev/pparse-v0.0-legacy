# FORMAT: om

Status: researched   Updated: 2026-12-04
Blocked: none for the clear-text header/partition table; `is_encrypt`-flagged variants are blocked (encrypted payload, never attempt key recovery)
Producer(s): Huawei Ascend CANN `atc` (ATC = Ascend Tensor Compiler); also `aclgrphBuildModel` / ACL online build; SVP (`PICO`) variants come from HiSilicon SVP NNIE-era tooling
Extensions: `.om`        Backlog: TASK-74

Identity resolution: `.om` here is the **Huawei Ascend "offline model"** (DaVinci OM)
produced by CANN's ATC compiler for Ascend 310/910 NPUs. `ident/extensions.py`
calls it "OM (Huawei MindSpore)" with maintainer "MindSpore / Huawei" and links
only to mindspore.cn - that is misleading: OM is a **CANN/GE (Graph Engine)**
artifact, not a MindSpore serialization. MindSpore's own formats are `.ckpt` and
MindIR (`.mindir`); MindSpore can *invoke* ATC/GE to get an `.om`, but the file
layout and the embedded protobuf are GE's (`ge.proto.ModelDef`). The same
`ident` entry also lists `.onnx/.pb/.engine/.bin` under `om`, which is wrong for
this format (those belong to ONNX / TF / TensorRT); see "Open questions".
Netron recognises a second, unrelated container under the same reader: `PICO`
(DaVinci OM **SVP**, Smart Vision Platform) - a different, tag-stream layout.

## Sources

| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| Netron `source/om.js` (local checkout commit dd82f5d, read 2026-12-04) | RE, reliable (working reader, marked `// Experimental` at line 1) | `IMOD` file header field-by-field, partition-table discovery with 4/8-byte alignment probing, partition type enum 0-12 and 20-24, `PICO`/SVP container, dtype table, weight slicing | MIT licence (Netron). Highest-value source for the container. |
| Netron `source/om-proto.js` + `source/om-metadata.json` (same checkout) | RE/derived | `ge.proto` message set compiled to JS; op metadata table | The protobuf used for partition 0 is `ge.proto.ModelDef`. |
| PKG `src/thirdparty/pparse/data/proto/ge_ir.proto` (shipped, Apache-2.0 header on the sibling `om.proto`) | official (Huawei-authored .proto) | `ModelDef`/`GraphDef`/`OpDef`/`TensorDescriptor`/`AttrDef`, `DataType` enum, `weight_size` (line 116), `data_offset` (line 123), `layout` (line 112) | This is GE's IR proto; it is what the existing pparse parser feeds partition 0 into. |
| PKG `src/thirdparty/pparse/data/proto/om.proto` (shipped, Apache-2.0, "Copyright (C) 2018 Huawei") | official | the older `domi.ModelDef` with `TargetType {MINI,TINY,LITE}`, `WeightDef`, per-op param messages, `QuantizeFactorParams` (line 136) | Legacy/Tiny-model lineage; **not** what Netron decodes. Keep both, select by evidence. |
| PKG `src/thirdparty/pparse/lazy/om/` (existing parser) + `view/om.py` | pparse-internal | header skip 0x100, u64 partition table, ModelDef -> protobuf | See "What this doc adds". |
| PKG `docs/notes/model-attrs.md` lines 20-74 | project notes | the exact `atc` command line used locally to produce a sample (yolov5su.onnx -> `.om`, `--soc_version=Ascend310`), and a public CANN docker image tag | Shows the producer path for generating small samples. |

Not consulted: any vendor material marked confidential/proprietary.

## Versions

| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| `version` u32 at 0x08; `>= 0x20000000` means the header carries a `model_num` u32 | CANN generations (unmapped to exact CANN releases) | below 0x20000000 the `model_num` field is absent, so every later field shifts by 4 bytes (unconfirmed which CANN release crossed it) | none pinned yet |
| `om_ir_version` u32 at 0x98 | independent of `version`; GE IR revision | - | - |
| `modeltype` u8 at 0x52: 0=IR model, 1=standard model, 2=OM Tiny model | - | Tiny model likely uses the older `domi` proto lineage (unconfirmed) | - |
| `PICO` / SVP container | HiSilicon SVP toolchain | wholly different layout (u32 offset table + tag stream), `version` comes from the model body | - |

Citations for the above: Netron `source/om.js` lines 365-384 (header fields),
line 377 (`model_num` gated on `version >= 0x20000000`), line 357 (`modeltype`
comment), lines 472-485 (`PICO`). All **unconfirmed** on bytes in this pass.

## Samples

| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| none local | - | - | - | `find` over PKG/tests/data and PKG/tests/labs for `*.om` found nothing (2026-12-04) | - | - |
| (producible) `yolov5su.om` | - | ~tens of MB | - | local ATC run documented in PKG/docs/notes/model-attrs.md | model-dependent | `atc --model=yolov5su.onnx --framework=5 --output=yolov5su --input_format=NCHW --input_shape="images:1,3,640,640" --soc_version=Ascend310` inside a CANN container |

For Phase B a *tiny* sample is better: compile a 1-op ONNX (e.g. a single
Add/Conv) through the same `atc` invocation; `atc` does not need Ascend hardware
to produce an `.om`, only the CANN toolkit. No public `.om` zoo was downloaded in
this pass (hard rule 4).

## Schema and family

- Schema: **official** for the graph payload (`ge_ir.proto` / `om.proto`, Apache-2.0
  Huawei headers) - already shipped in `src/thirdparty/pparse/data/proto/`, so
  shippable. **None** for the binary container header/partition table: that is
  RE-only (Netron) plus whatever is in public CANN headers (see Open questions).
- Netron reader: **yes** - `source/om.js` (833 lines), `source/om-proto.js`,
  `source/om-metadata.json`.
- Family (SKILL §4 catalog) and parser to copy: **Partitioned proprietary
  container** - and `lazy/om` *is* the catalog's reference parser for that row.
  The embedded partition 0 is the "Protobuf graph (+ weights beside)" row,
  handled by `lazy/protobuf`.

## Identification

- Magic / signature: ASCII `IMOD` at offset 0 (= u32 LE 0x444F4D49), or `PICO`
  at offset 0 for the SVP variant. Netron additionally requires
  `stream.length >= 256` (om.js lines 338-343). Evidence: E4 (magic + the
  256-byte header it introduces).
- Cheap structural checks (<= 4 KiB head):
  - `headsize` u32 @ 0x04 should be the offset of the partition table
    (0x100 for the 256-byte header seen in Netron's layout; it is read from the
    file, not assumed).
  - at `headsize`: `count` u32 (then the table). For each of `count` entries of
    3 words (u32 or u64 - probe both, see below): `type < 32`, types unique,
    `offset + size < file_length`. Netron uses exactly these three sanity
    predicates to decide the word width (om.js lines 393-400).
  - table size = `4 + (align-4) + count*3*align`; partition data base =
    `headsize + table_size`; all partition spans must tile/fit inside
    `[base, file_end)`. A type-0 (MODEL_DEF) partition must exist (om.js line 406).
  - partition 0 must decode as `ge.proto.ModelDef` protobuf.
- Distinguish from: TensorRT `.engine`/`.plan` (no `IMOD`), MindSpore MindIR
  (plain protobuf, no magic), RKNN (`RKNN` magic), Cambricon, Hailo HEF - see
  the sibling docs `FORMAT-tensorrt.md`, `FORMAT-rknn.md`, `FORMAT-cambricon.md`,
  `FORMAT-hailo.md`. `.om` is also used by unrelated products (OpenMandriva, old
  "Object Model" files) - magic resolves it.
- Probe design: `Rank.MAGIC` on `IMOD` (already implemented) **plus** `IMOD`'s
  sibling `PICO` (not implemented), `Rank.EXTENSION` on `.om`; weak signals:
  `headsize == 0x100`, printable `name` field at 0x54, printable
  `platform_version` at 0xA0, partition-table predicates above.

## File map

Unconfirmed, from Netron `source/om.js` only (no local sample read in this pass):

| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0x000 | 4 | `magic` | ASCII `IMOD` | E4 (om.js 341) | yes (pparse probe) |
| 0x004 | 4 | `headsize` | u32 LE | E2 (om.js 365) | no (pparse hardcodes 0x100) |
| 0x008 | 4 | `version` | u32 LE | E2 (om.js 366) | no |
| 0x00C | 64 | `checksum` | bytes (likely SHA-256-ish digest, gated by `is_checksum`) | E1/E2 (om.js 367) | no |
| 0x04C | 4 | `length` | u32 LE | E2 (om.js 368) | no |
| 0x050 | 1 | `is_encrypt` | u8 | E2 (om.js 369) | no |
| 0x051 | 1 | `is_checksum` | u8 | E2 (om.js 370) | no |
| 0x052 | 1 | `modeltype` | u8 (0=IR, 1=standard, 2=Tiny) | E2 (om.js 371) | no |
| 0x053 | 1 | `genmode` | u8 (0=offline, 1=online) | E2 (om.js 372) | no |
| 0x054 | 32 | `name` | UTF-8, NUL-padded | E2 (om.js 373) | no |
| 0x074 | 4 | `ops` | u32 LE (op count) | E2 (om.js 374) | no |
| 0x078 | 32 | `userdefineinfo` | bytes | E2 (om.js 375) | no |
| 0x098 | 4 | `om_ir_version` | u32 LE | E2 (om.js 376) | no |
| 0x09C | 4 | `model_num` | u32 LE, **only if** `version >= 0x20000000` | E2 (om.js 377) | no |
| 0x0A0 | 20 | `platform_version` | UTF-8 | E2 (om.js 378) | no |
| 0x0B4 | 1 | `platform_type` | u8 | E2 (om.js 379) | no |
| 0x0B5 | 3 | `padd` | padding | E2 (om.js 380) | no |
| 0x0B8 | 8 | `model_length` | u64 LE | E2 (om.js 381) | no |
| 0x0C0 | 1 | `need_check_os_cpu_info` | u8 | E2 (om.js 382) | no |
| 0x0C1 | 1 | `is_unknow_model` | u8 (0=static, 1=dynamic shape) | E2 (om.js 383) | no |
| 0x0C2 | 62 | `reserved` | bytes | E2 (om.js 384) | no |
| `headsize` | 4 (+4 pad when align=8) | partition `count` | u32 LE | E3 (om.js 389-391) | yes (read as u64; LE-equivalent when padded) |
| +  | `count * 3 * align` | partition table | `(type, offset, size)` triples, align 4 or 8 | E4 (om.js 393-400) | yes (align=8 only) |
| `headsize + table_size + entry.offset` | `entry.size` | partition payload | per type below | E4 | type 0 only |

The field offsets in the left column are **derived by summing the widths Netron
reads in order** (and happen to total exactly 0x100 when `model_num` is present),
which is why `headsize == 0x100` is expected; they are not quoted from a Huawei
header file. Treat them as E2 until checked against a sample.

## Structures

Partition types (Netron om.js lines 413-457; comments are Netron's, which match
GE's `ModelPartitionType` naming):

| type | Name | Content |
| --- | --- | --- |
| 0 | MODEL_DEF | `ge.proto.ModelDef` protobuf (required) |
| 1 | WEIGHTS_DATA | flat weight blob; tensors index into it by byte offset |
| 2 | TASK_INFO | task/schedule descriptors |
| 3 | TBE_KERNELS | compiled TBE kernel binaries |
| 4 | CUST_AICPU_KERNELS | custom AI CPU kernel binaries (.so) |
| 5 | DEVICE_CONFIG / SO_BINS | u32, then repeated `{u32 length, bytes name, u32 device}` records (om.js 426-440) |
| 6 | FLOW_MODEL | flow (multi-graph) model |
| 7 | FLOW_SUBMODEL | flow submodel |
| 8 | MODEL_INOUT_INFO | model input/output info |
| 9 | STATIC_TASK_DESC | - |
| 10 | DYNAMIC_TASK_DESC | - |
| 11 | TASK_PARAM | - |
| 12 | TILING_DATA | - |
| 20-24 | PRE_MODEL_DESC, PRE_MODEL_SQE, PRE_KERNEL_ARGS, PRE_MODEL_DESC_EXTEND, BUNDLE_MODEL_INFO | - |

`PICO` / SVP container (om.js 472-485, unconfirmed): `PICO` magic, u32 reserved,
u32 `size`, u32 `param_size`, u32 `param_offset`, u32 `tmp_bufsize`,
u32 `tfm_offset`, u32 `tfm_size`; the model body between `param_offset+param_size`
and `tfm_offset` is a **tag stream** (`tag & 0x1fff` selectors, e.g. 0x800D name,
0x600A batch_num, 0x0114 layer name, 0x0152 layer type - om.js 540-702) with a
type nibble encoding the value width (om.js 770-780).

## Tensors

- Metadata: `ge.proto.TensorDescriptor` inside the `ModelDef` partition -
  `layout` string e.g. "NCHW"/"NHWC"/"ND" (ge_ir.proto:112), `weight_size`
  int64 (ge_ir.proto:116), `data_offset` int64 (ge_ir.proto:123), shape via
  `ShapeDef` (ge_ir.proto:100), dtype via the `DataType` enum (ge_ir.proto:5-...).
- Data: constants appear as `Const` ops whose `attr["value"].t` holds either
  inline `data` bytes **or** nothing, in which case the bytes come from the
  WEIGHTS_DATA partition (type 1) at `attr.merged_offset.i` if present, else at
  `desc.data_offset`, for `desc.weight_size` bytes (om.js 65-79). So the offset
  base is the *start of partition 1*, not the file.
- dtype mapping: GE `DataType` enum -> registry names, from both
  `ge_ir.proto` and Netron's ordered name table (om.js 500-505):
  `DT_FLOAT=1`->F32, `DT_FLOAT16=2`->F16, `DT_INT8=3`, `DT_UINT8=4`,
  `DT_INT16=5`, `DT_UINT16=6`, `DT_INT32=7`, `DT_INT64=8`, `DT_UINT32=9`,
  `DT_UINT64=10`, `DT_BOOL=11`, `DT_DOUBLE=12`, `DT_STRING=13`,
  `DT_DUAL_SUB_INT8=14`, `DT_DUAL_SUB_UINT8=15`, `DT_COMPLEX64=16`,
  `DT_COMPLEX128=17`, `DT_QINT8=18`, `DT_QINT16=19`, `DT_QINT32=20`,
  `DT_QUINT8=21`, `DT_QUINT16=22`, `DT_RESOURCE=23` (and more past 23 in the
  proto - read the file for the tail). Ascend-specific oddities for the dtype
  registry (decision-2): the `DUAL_SUB_*` pair, the `QINT*`/`QUINT*` family, and
  `DT_RESOURCE`.
- Quantization: the legacy `om.proto` carries `QuantizeFactorParams` /
  `QuantizeFactor` with scale/offset blobs and *offsets into weight data*
  (om.proto:111-144); in the GE lineage quant params ride as op attributes.
  Unconfirmed which appears in current ATC output.

## Graph

- `ge.proto.ModelDef` -> repeated `GraphDef` (ge_ir.proto:168) -> repeated
  `OpDef` (ge_ir.proto:140). Netron maps one module per `GraphDef`
  (om.js 29-37), so **multiple graphs per file** are normal (and `model_num`
  in the header suggests multiple *models* per file too).
- Edges are **names**: `op.input[i]` is the string `"<producer_name>:<index>"`;
  `src_index == -1` marks a **control dependency** (om.js 112-123). Output values
  are named `"<op.name>:<i>"`. So the graph is a name-keyed DAG, not an index table.
- `Const` ops are folded into initializers (om.js 63-82). Attributes are
  `AttrDef` with a oneof over i/f/b/s/t/list/func (ge_ir.proto:36-92);
  `relu_flag` is a fused-activation attribute Netron expands into a chained node
  (om.js 150-155), i.e. **op fusion is visible in attributes**.
- Subgraphs/control flow: GE represents them via `func`/`NamedAttrs`
  (ge_ir.proto:93) and via FLOW_MODEL/FLOW_SUBMODEL partitions; not explored.

## Provenance metadata

In the file header: `name` (0x54), `platform_version` (0xA0), `platform_type`,
`om_ir_version`, `ops` count, `genmode` (offline/online build),
`userdefineinfo`, `is_unknow_model` (dynamic shape). In `ModelDef`: `attr`
map typically carries ATC build options and the SoC version (unconfirmed which
keys). Partition 5 (DEVICE_CONFIG/SO_BINS) names device-specific `.so` binaries.

## Companion files and dependencies

Self-contained: weights, kernels and task info are all partitions of the one
`.om`. No new container type is needed - the only embedded format is protobuf,
which `lazy/protobuf` already handles, and nothing is compressed. Hence **no
`pparse-cont:` task is required for om** (checked `lazy/` on 2026-12-04:
protobuf present; no HDF5/zip/msgpack need here).

## Schemas

- `src/thirdparty/pparse/data/proto/ge_ir.proto` + compiled `ge_ir.pb` - used by
  the existing parser via `init_msgtype=".ge.proto.ModelDef"`.
- `src/thirdparty/pparse/data/proto/om.proto` + `om.pb` - legacy `domi` lineage,
  currently unused by `lazy/om`.
- Upstream version of either is not recorded in the package; see Open questions.

## Inferences

| Claim | Evidence | Counter-evidence checked |
| --- | --- | --- |
| The `IMOD` header is 256 bytes when `model_num` is present | E2/E3: Netron's field widths sum to exactly 0x100 (om.js 365-384) **and** `lazy/om/state.py:156` independently hardcodes `FILE_HEADER_SIZE = 0x100`; `headsize` is nevertheless a field, so do not assume it | two independent sources agree; no sample read |
| The 0x80 value in `lazy/om/state.py:157` is the *partition table size*, not a "ModelDef header" | E3 arithmetic: for 5 partitions at align 8, `4 + 4 + 5*3*8 = 128 = 0x80`, matching Netron's `size` formula (om.js 391); the code's own comment says as much | holds only for `count == 5`; the parser is therefore accidentally correct on 5-partition files and wrong otherwise (see below) |
| Partition `offset` is relative to `headsize + table_size`, not to the file | E4: om.js 409-411 | pparse computes `base + 0x100 + offset + 0x80`, which equals it only in the 5-partition/align-8/headsize-0x100 case |
| `is_encrypt` (u8 @ 0x50) selects an encrypted-payload variant | E1 (field name only, om.js 369) | no encrypted sample seen; **no key recovery will be attempted** - such partitions stay opaque/`encrypted` regions |

No fingerprint check was possible: no `.om` sample exists under PKG/tests, and
nothing freely downloadable and small was fetched in this pass. Status stays
`researched`.

## What this doc adds beyond the existing parser

`lazy/om` (109 + 17 + 141 lines) identifies `IMOD`, swallows 0x100 bytes as an
opaque `file_header` blob, reads a u64 count + u64 triples, and routes
partition 0 into `lazy/protobuf` with `.ge.proto.ModelDef`. This doc adds:

1. **The header field layout** (21 named fields incl. `headsize`, `version`,
   `is_encrypt`, `is_checksum`, `name`, `om_ir_version`, `platform_version`,
   `model_length`) - today they are one opaque 256-byte blob.
2. **`headsize` must be read, not assumed 0x100**, and the version gate at
   `0x20000000` that shifts every field after `om_ir_version` by 4 bytes.
3. **Partition-table word width is 4 *or* 8 bytes**, chosen by a validity probe
   (`type < 32`, unique types, `offset+size` in range). pparse assumes 8.
4. **The data base is `headsize + table_size`** with `table_size` computed from
   `count`; pparse's `+ 0x80` is a 5-partition coincidence, and its
   `size - MODELDEF_HEADER_SIZE` truncates the ModelDef partition by 0x80 bytes
   (likely a real bug, `state.py:167`).
5. **The real partition enum** (0-12, 20-24). `lazy/om/meta.py` has
   `TASKDEF=2, FLOWDEF=3`; upstream naming is TASK_INFO=2, TBE_KERNELS=3,
   CUST_AICPU_KERNELS=4, DEVICE_CONFIG=5, FLOW_MODEL=6, FLOW_SUBMODEL=7, ...
6. **Where weights live and how tensors address them** (partition 1 +
   `merged_offset`/`data_offset` + `weight_size`), enabling the tensor tier.
7. **Graph edge encoding** (`"name:index"` strings, `-1` = control dep) and the
   `Const`-op-as-initializer convention.
8. **The parsable structure of partition 5** (DEVICE_CONFIG record loop).
9. **The `PICO`/SVP sibling container** sharing the `.om` extension, which the
   probe currently misses (and `match_magic()` returns `False` unconditionally,
   so magic matching leans entirely on `probe()`).
10. **Corrections to `ident/extensions.py`** (not MindSpore; bogus extension list).

## Open questions / next session

- No sample. First Phase B step: build a 1-op `.om` with `atc` in a CANN
  container (see PKG/docs/notes/model-attrs.md for the exact invocation), then
  check `headsize`, the partition-table word width, and whether the header's
  field offsets match the table above.
- The authoritative Huawei header (`ModelFileHeader` / `ModelPartitionType`,
  `MODEL_FILE_MAGIC_NUM`, `MODEL_FILE_HEAD_LEN`) was **not obtained**. Negative
  finding, 2026-12-04: `raw.githubusercontent.com/Ascend/metadef` (`types.h`,
  `ge_types.h`), `Ascend/ge` (`inc/framework/common/helper/model_helper.h`),
  `Ascend/ascend-toolkit`, `github.com/Ascend/metadef` (repo root) and
  `mindspore-ai/graphengine/.../types.h` all returned HTTP 404, and GitHub code
  search is behind a sign-in wall. The repos appear renamed/moved - next session
  should locate the current public home (try Gitee `ascend/metadef`,
  `ascend/graphengine`, or the CANN community source tarballs) since that header
  would lift the whole header table from E2 to E5. Public-only material; vendor
  material marked confidential must not be used.
- Which CANN release crossed `version >= 0x20000000`; what `platform_type`
  values mean; whether `checksum` (64 bytes) is SHA-512 or a padded SHA-256.
- Whether current ATC output ever uses the legacy `domi.ModelDef`
  (`modeltype == 2`, OM Tiny) rather than `ge.proto.ModelDef`.
- Encrypted variants: what `is_encrypt` implies for the partition table itself
  (is the table clear-text?), and whether a key-id field exists. Record on TASK-8.
- Upstream commit/version for the two shipped `.proto` files is unrecorded.
- Sibling formats with no Backlog task seen while researching: MindIR
  (MindSpore `.mindir`) - named here only, no task created.

## Test vectors

Not covered in breadth pass (no sample). Once one exists, record: `headsize`,
partition count and the `(type, offset, size)` triples, ModelDef byte length,
op count vs. header `ops` field, WEIGHTS_DATA length vs. sum of `weight_size`,
and coverage %.

Priority note: Phase A: status=researched schema=official netron=yes samples=none blockers=none family=Partitioned proprietary container effort=M
