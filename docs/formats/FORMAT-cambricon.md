# FORMAT: cambricon

Status: metadata (partial)   Updated: 2026-12-22
(input/output shapes, function names, stored segments; the compiled code and everything inside it stay opaque)
Blocked: needs toolchain Cambricon Neuware / CNRT (proprietary, no public spec) and more samples: one file per layout is known
Producer(s): Cambricon offline-model generators (CNML/CNRT era: e.g. `genoff` from Cambricon Caffe/PyTorch, unconfirmed); version string `cambricon_offlineV1.01.001.170918.1e87ec5` seen in one sample
Extensions: `.cambricon` (companion `.cambricon_twins`, unconfirmed)        Beads: yannt-fl8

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
- Probe design: Rank.MAGIC for either prefix, Rank.STRUCTURE for layout B when the body tag is where 0x424 says; weak signal: `.cambricon` extension; `.cambricon` substring in the length-prefixed name at 0x10 (variant B).

## File map
Layout A, `cambricon_offlineV1...` (177,497 bytes):

| Offset | Length | Name | Evidence | Parsed? |
| --- | --- | --- | --- | --- |
| 0 | 0x95 | version string, zero filled | signature | yes |
| 0x95 | 76 | input and output | E3 | yes |
| 0xE1 | 1112 | unknown numbers | - | opaque |
| 0x539 | 544 | segment table | E4 | yes |
| 0x759 | 76,160 | 31 data segments | E4 | bytes only |
| 0x130D9 | 99,456 | 2 code segments | E4 | opaque |

Layout B, `\x7fMEF` (5,799,340 bytes):

| Offset | Length | Name | Evidence | Parsed? |
| --- | --- | --- | --- | --- |
| 0 | 16 + n | magic, two u32s, name | E3 | yes |
| 0x2D | 1015 | leftover process memory with a few strings | - | opaque |
| 0x424 | 16 | offset and size of the body | E4 | yes |
| 0x434 | 20 | body header, function count | E3 | count only |
| 0x448 | 8 | function size | E3 | yes |
| 0x450 | 5,798,108 | compiled function | E3 | opaque |
| 0x587D2C | 124 | inputs, outputs and name | E3 | yes |
| 0x587DA8 | 4 | `CDHB` | E3 | yes |

## Structures
Little-endian, unaligned in layout A.

```
A  0x95 u32 1, 2 x blob                 blob: u32 1, u32 n, c, h, w, u64 begin, u64 end   (device addresses)
   ...  u64 count, count x (u64 address, u64 bytes)    data
        u64 count, count x (u64 address, u64 bytes)    code
        the segments in that order, without padding, to the end of the file
B  7F 4D 45 46, u32 0x1E031414, u32 1, u32 length + name
   0x424 u64 offset, u64 size of the body, which ends the file
   body      "wfcs", 12 bytes, u32 functions, function..., "CDHB"
   function  u64 size, that many bytes from "hdxf" to "ZLYF",
             u32 count + inputs, u32 count + outputs, u32 length + name, zeros to a multiple of 4
   tensor    u64 size (its own 8 included: 40 + 4 x rank), u32 0x14260609, u32 rank, u32 dims..., 6 x u32
```

The place of the table in layout A is not pointed at by anything known, so the parser looks for it: two lists whose addresses run on,
each rounded up to 256, across both.

## Tensors
Layout A keeps constants as separate segments, mostly half floats by their value distribution (E1), with no names, types or shapes.
Layout B has them inside the compiled function. Neither yields tensors.

## Graph
None is stored as such. Layout B names its functions and gives their input and output shapes; layout A has one unnamed function.

## Provenance metadata
Variant A: version/date/hash string at offset 0 (sample). Variant B: model name string at
0x10; short hex-like strings (`e305678`, `ced9e6a`) in the head, possibly git hashes (E0).

## Companion files and dependencies
- `.cambricon_twins`: text summary written beside the model by `genoff` (forum snippet; unconfirmed). Could be claimed by name via scanner `Claim`.
- No container parser needed (not zip/tar/protobuf as far as seen).

## Schemas
none.

## Inferences
- A, blobs (E3): `end - begin` of input and output, 9,056,640 and 6,060,544, are stored again at 0x18D and 0x28D.
- A, segment table (E4): 33 addresses run on without a gap at 256-byte rounding; the 33 sizes add up to exactly the bytes left.
- B, body (E4): offset + size is the file size; tags at both ends.
- B, function (E3): the stored size lands on `ZLYF`; the descriptions after it end exactly at the closing tag. The tensor sizes agree
  with their ranks. One function, so the repetition of the record is assumed. The padding is seen once (7-byte name).
- B, the function's inside (E1-E2, not coded): the same tensor records appear before `ZLYF`; sections seem to start with `u32 header
  size, u32 number` (4 at 0x508, 7 at 0x704, 8 at 0x754, 9 to 14 near the end). Section 8 lists sizes 5,272,736 and 524,288, which
  from 0x77C end at 0x587BDC, inside the zeros where section 9 follows.
- B: values such as `0x00007f8f........` are heap pointers of the writer. They carry no information and differ from run to run.

## Open questions / next session
- A second file of either layout, with other shapes, to test the 1112 bytes before the segment table and the section headers of B.
- A: which segment feeds which operation. The numbers 48, 530, 9, 3 at 0x505 look like one layer's parameters.
- `.cambricon_twins` (text summary by `genoff`) unseen.
- MagicMind `.magicmind` is another format and needs its own issue.

## Test vectors
- A: 33 segments (31 data, 2 code), input 1x1x530x530, output 1x1x1590x1590, 43 % of the bytes known.
- B: 1 function `subnet0`, input 4x128x64x3, output 4x128, 217 bytes known; the rest is one compiled function.
