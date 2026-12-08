# FORMAT: cambricon

Status: identified   Updated: 2026-12-04
(identified = magic confirmed by a first/last 4 KiB fingerprint check on two public samples; nothing else confirmed on bytes)
Blocked: needs toolchain Cambricon Neuware / CNRT (proprietary, no public spec); no container blocker
Producer(s): Cambricon offline-model generators (CNML/CNRT era: e.g. `genoff` from Cambricon Caffe/PyTorch, unconfirmed); version string `cambricon_offlineV1.01.001.170918.1e87ec5` seen in one sample
Extensions: `.cambricon` (companion `.cambricon_twins`, unconfirmed)        Backlog: TASK-25

Scope resolution: "cambricon" here means the **CNRT offline model** file loaded with
`cnrtLoadModel` / `cnrtLoadModelFromMem` (Cambricon MLU100/MLU2xx-era runtime). The
newer **MagicMind** serialized model (`.magicmind`, loaded with
`magicmind::IModel::DeserializeFromFile`) is a different artifact with a different
header; it is listed under "Distinguish from" and "Open questions", not covered here.
`.cnmodel` (named in the assignment) was **not found in any source**; `.mlu` and
`.model` are named for Cambricon only in `docs/notes/model-attrs.md:21` (no source).

## Sources

| Source | Kind | Covers | Notes |
| --- | --- | --- | --- |
| `src/thirdparty/pparse/ident/extensions.py:94-105` | pparse seed | ext `.cambricon`, maintainer, "hardware-specific compiled binaries or proprietary formats" | No magic recorded there. |
| Netron `source/view.js:7348` (local checkout dd82f5d, accessed 2026-12-04) | RE (magic only) | `.cambricon` registered with no reader module (`register('', ...)`) | MIT. |
| Netron `source/view.js:7910-7911` | RE (magic only) | Signatures `^\x7fMEF` and `^cambricon_offline` -> error "File contains Cambricon model." | Netron rejects the file; it never parsed it. |
| Netron `test/models.json:31-37, 183-189` | samples | Two public samples (see Samples), expected error string | MIT. |
| Netron issue #917 "Cambricon support", https://github.com/lutzroeder/netron/issues/917 (2026-12-04) | RE/folklore | Samples attached; closed "not planned" | Maintainer gave no layout. |
| Netron removed `source/cambricon.js` at commit 692919be4943 (raw.githubusercontent.com, 2026-12-04); removed in 14d7d7e930ad (2024-09-24) | RE (magic only) | Same two prefixes checked on first 20 bytes; `open()` throws "File contains undocumented Cambricon data." | Confirms there was never a layout in Netron. |
| Cambricon EasyDK v3.1.0 `src/easyinfer/model_loader.cpp:155-198`, `infer_server/src/model/model_cnrt.cpp:179-213` (https://github.com/Cambricon/easydk/tree/v3.1.0, 2026-12-04) | official code (loader user, not the format) | Load path: `cnrtLoadModel(path)` / `cnrtLoadModelFromMem(ptr)` -> `cnrtExtractFunction(model, function_name)`; per-function I/O queried via `cnrtGetInput/OutputDataShape/Type/Size`; `cnrtQueryModelParallelism`, `cnrtQueryModelStackSize` | Apache-2.0. Shows a model holds **named functions** (e.g. "subnet0"); file parsing is inside closed-source libcnrt. |
| Cambricon forum, https://forum.cambricon.com/show-3-611-1.html and show-3-2031-1.html (search snippets only; site timed out 2026-12-04) | folklore | `genoff.py` writes `<name>.cambricon` + `<name>.cambricon_twins` (human-readable summary of inputs/layout/shape) | **Unconfirmed**: page bodies not read. |
| HF `pragnyanramtha/cambricon-magicmind-header-badalloc-poc` (2026-12-04) | RE (security PoC) | MagicMind `.magicmind`: 0x50-byte `ModelHead`, magic qword at 0x10, protobuf-size qword at 0x18; MagicMind 1.8.0 | Different format; license not stated. Unconfirmed. |
| Cambricon patents (e.g. US11699073, US11853760) | patent | "offline model" concept, conversion to target hardware attributes | No byte layout. |

## Versions

| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| Variant A: ASCII header `cambricon_offlineV<x>` | String `V1.01.001.170918.1e87ec5` (looks like version + date 2017-09-18 + git hash, E1) | - | SR_face_x3_530x530.cambricon |
| Variant B: magic `\x7fMEF` | unknown; sample name suffix `_v140` (maybe CNRT/toolchain 1.4.0, E0) | Entirely different header (binary) | deepsort_4c4b_bgr_270_v140.cambricon |

Mapping of variants to MLU generations (MLU100 vs MLU220/270) is **unconfirmed**.

## Samples

| File | sha256 | Size | Version | Source | License | Produced by |
| --- | --- | --- | --- | --- | --- | --- |
| SR_face_x3_530x530.cambricon | f5f1eaebdd9eb4085b79071e160e796e9e43caf215c6c537bbb5a5cf43af7be7 | 177 497 | A | https://github.com/lutzroeder/netron/files/8783172/SR_face_x3_530x530.cambricon.zip (36 684 B zip) | not stated (issue attachment) | unknown |
| deepsort_4c4b_bgr_270_v140.cambricon | ecebc54618919e732976e22807b630266906332ef4a916f7d9bb0c2dff07f74f | 5 799 340 | B | https://github.com/lutzroeder/netron/files/8783170/deepsort_4c4b_bgr_270_v140.cambricon.zip (2 363 792 B zip) | not stated | unknown; name hints "270" = MLU270, 4 core / 4 batch (E0) |

Downloaded only to the session scratchpad for the fingerprint check; not committed
(license unknown). Cambricon ModelZoo (gitee) ships scripts/links, not offline models;
producing new samples needs the Neuware SDK + MLU-enabled Caffe/PyTorch (`genoff`),
not freely available.

## Schema and family
- Schema: **none** (no public spec, `.proto` or `.fbs`; loader is closed-source libcnrt).
- Netron reader: **no** (signature-only rejection, `view.js:7910-7911`; former `cambricon.js` was signature-only too).
- Family (§4): no row fits well; closest is "Partitioned proprietary container" -> `lazy/om` as the template, but with no partition table known. Treat as "compiled artifact + opaque kernels".

## Identification
- Magic / signature:
  - Variant A: ASCII `cambricon_offline` at 0 (Netron `view.js:7911`; confirmed on SR_face sample, E1 as structure, fingerprint match). In the sample the ASCII version string is 41 bytes (0x00-0x28) followed by zero fill.
  - Variant B: `7F 4D 45 46` (`\x7fMEF`) at 0 (Netron `view.js:7910`; confirmed on deepsort sample).
- Cheap structural checks (<=4 KiB head), from the one variant-B sample only, unconfirmed beyond it:
  - u32le @0x08 = 1; u32le @0x0C = 29 = length of the ASCII string at 0x10 (`deepsort_4cm_4batch.cambricon`). Length-prefix pattern repeats at the file end: u32le 7 + `subnet0` (see Inferences).
  - Variant A: `V` follows `cambricon_offline`; NUL-terminated ASCII then zeros.
- Distinguish from: ELF (`\x7fELF`, differs only in byte 1-2 `ME` vs `EL`; probe must compare all 4 bytes); MagicMind `.magicmind` (magic at 0x10 per PoC page, unconfirmed); Huawei OM (`IMOD`/`PICO`, Netron `om.js:342`), Sophgo BModel (`\xEE\xAA\x55\xFF`) and CviModel (`CviModel`) (Netron `view.js:7909`, `view.js:7912`).
- Probe design: Rank.MAGIC for either prefix; weak signal: `.cambricon` extension; `.cambricon` substring in the length-prefixed name at 0x10 (variant B).

## File map
not covered in breadth pass (no source states a layout).

## Structures
not covered in breadth pass.

## Tensors
not covered in breadth pass. From EasyDK only: per-function input/output shapes and
data types exist in the file (queried via `cnrtGetInputDataShape` / `cnrtGetInputDataType`),
location unknown. Op names `Sub`, `Equal`, `FloorDiv` appear as ASCII in the first 4 KiB of
the variant-B sample (E1), so some graph/op metadata is stored in clear.

## Graph
not covered in breadth pass. A model contains one or more named functions/subnets
(`cnrtExtractFunction(..., function_name)`, EasyDK `model_loader.cpp:191`; strings `subnet0`,
`subnet01` in the sample). Whether a full op graph or only compiled MLU instructions + I/O
descriptors is stored is unknown.

## Provenance metadata
Variant A: version/date/hash string at offset 0 (sample). Variant B: model name string at
0x10; short hex-like strings (`e305678`, `ced9e6a`) in the head, possibly git hashes (E0).

## Companion files and dependencies
- `.cambricon_twins`: text summary written beside the model by `genoff` (forum snippet; unconfirmed). Could be claimed by name via scanner `Claim`.
- No container parser needed (not zip/tar/protobuf as far as seen).

## Schemas
none.

## Inferences
- Magic `\x7fMEF` at 0 (variant B) and `cambricon_offline` at 0 (variant A): match on both public samples, fingerprint check 2026-12-04 (E1 as layout, but signature confirmed; agrees with Netron).
- Variant B: u32le @0x0C is the byte length of the ASCII name at 0x10 (29 = 29), and the file ends with u32le 7 + `subnet0` (7 bytes) + `CDHB`: length-prefixed strings without NUL (E3 within one sample, two instances; not checked on a second B sample).
- Variant B head contains many 8-byte LE values of the form `0x00007f8f........` / `0x00007f90........` (e.g. @0x38, @0x40), resembling x86-64 user-space heap pointers: the writer appears to dump raw in-memory structs (E1). Consequence: such fields are non-deterministic and meaningless for parsing.
- Variant B tail contains 4-char ASCII tags readable as `atiR`, `ZLYF`, `CDHB` (E1; possibly LE u32 section tags).
- Counter-evidence checked: SR_face tail is a dense repetitive 16-bit pattern (`51 2A 79 17 51 ED 79 17`...), no tags or strings, so variant A has a different trailer.

## Open questions / next session
- Does any public spec or open-source writer of the CNRT offline model exist (Cambricon Caffe/TensorFlow forks, `cnrt.h` with struct definitions)? Search Cambricon GitHub/gitee for `cnrtModel` serialization and `genoff` source.
- Read the two forum posts (site timed out) for the `.cambricon_twins` format.
- Variant B: scan for more length-prefixed strings and `XXXX` tags across the whole file to find a section table; check whether `ZLYF`/`CDHB`/`atiR` tags bound regions.
- Variant A: determine endianness (head after 0x30 has ambiguous 16-bit/32-bit values).
- `.cnmodel`, `.mlu`, `.model` extensions: no evidence found; confirm or drop.
- MagicMind `.magicmind` (and Cambricon PyTorch/MagicMind serialized engines) deserve a separate task/FORMAT doc; the PoC page claims a protobuf payload after a 0x50-byte head.
- Quantization: CNML-era models were commonly int8/int16 with fixed-point positions (folklore, no source read); check in Phase B.

## Test vectors
not covered in breadth pass.

Priority note: Phase A: status=identified schema=none netron=no samples=public blockers=toolchain:cambricon-neuware-cnrt family=Partitioned proprietary container effort=L
