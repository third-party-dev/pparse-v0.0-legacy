# FORMAT: vnnmodel

Status: identified   Updated: 2026-12-04
(identified = Netron's magic confirmed on the first/last 4 KiB of three public samples; no structure decoded)
Blocked: needs toolchain JOYY VNN SDK (runtime binary-only, no converter and no format spec published); no container blocker
Producer(s): JOYY Inc. (Guangzhou Joyy Information Technology Co., Ltd.) "VNN" SDK; all public models are tagged `[1.0.0]` in their file names        Extensions: `.vnnmodel` (+ optional companion `*_process_config.json` / `*_label.json`)        Backlog: TASK-69

**Identity resolution.** `.vnnmodel` is the model file of **JOYY's VNN SDK**, a
lightweight on-device inference framework (Android, iOS, Windows, macOS, Linux) used for
live streaming and short-video effects: face landmarks, segmentation, stylisation,
gesture, pose and so on. It is **not**:
- a "Verifiable Neural Networks" (VNN-COMP / VNNLIB) file. That is what TASK-69 and
  `src/thirdparty/pparse/ident/extensions.py:844-855` claim, and it is **wrong**. VNN-COMP
  benchmarks ship plain ONNX models plus `.vnnlib` property files. No source uses a
  `.vnnmodel` extension for them;
- VeriSilicon/Vivante ovxlib "vnn_*" generated code from Acuity (see
  [FORMAT-acuity.md](FORMAT-acuity.md));
- Cambricon ([FORMAT-cambricon.md](FORMAT-cambricon.md)) or Samsung NNC
  ([FORMAT-nnc.md](FORMAT-nnc.md)).

Netron registers `.cambricon`, `.vnnmodel` and `.nnc` in a single
`register('', [...])` call (`source/view.js:7348`). The only reason is that all three
are stubs that Netron recognises and rejects without a reader. The call says nothing
about how the formats are related.

## Sources

| Source | Kind | Covers | Notes |
| --- | --- | --- | --- |
| Netron `source/view.js:7348` (local checkout dd82f5d, MIT, accessed 2026-12-04) | RE (magic only) | `.vnnmodel` is registered with no reader module | |
| Netron `source/view.js:7948` | RE (magic only) | `{ name: 'VNN model', value: /^\x2F\x4E\x00\x00.\x00\x00\x00/, identifier: /.vnnmodel$/ }`: Netron raises "Invalid file content. File contains VNN model." | Netron uses the first 4 KiB only (l.7952). |
| Netron issue #1367 "VNN support", https://github.com/lutzroeder/netron/issues/1367 (2024-09-25, accessed 2026-12-04) | RE / folklore | Links the sample `joyycom/VNN/models/vnn_face278_data/face_mobile[1.0.0].vnnmodel`. Closed "not planned"; the linked commit 7559e81 is "Detect invalid content (#1367)" | Confirms identity = JOYY VNN. The maintainer gave no layout. |
| `github.com/joyycom/VNN` (original repo) | official (SDK) | | **Gone**: HTTP 404 on web and API (2026-12-04). |
| Gitee mirror `https://gitee.com/flyaha/VNN` (master, 29 commits, no tags; accessed 2026-12-04) | official SDK mirror | README; `libs/` (prebuilt `libvnn_core.so` etc., headers `libs/headers/*.h`); `models/` (24 `.vnnmodel` files); `doc/*.md` per capability | MIT (`license.txt`, (c) 2021 Guangzhou Joyy). The README roadmap lists "publish libs core source" and "model conversion toolchain" as **future** items: there is no engine source and no converter (WebFetch summary, unconfirmed). The README thanks ncnn, ppl.nn, MNN, TNN and RapidJSON. |
| Gitee mirror `libs/headers/vnn_face.h:14`, `vnn_kit.h:14` | official API | `VNN_Create_Face(handle, argc, argv[])`: models are passed as argv strings (paths); `VNN_GetKitVersion(major, minor)` | No format details in the headers. |
| Fingerprint check (this doc, see Inferences) | RE | magic, length-prefixed strings, kernel-name tables | First/last 4 KiB of 3 samples. |

## Versions

| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| unknown (only one generation public) | VNN SDK as of 2021. Every model name carries `[1.0.0]`, which is probably the model version, not the format version (E1) | - | Gitee `models/` |

## Samples

All are public in the Gitee mirror under `models/<dir>/` (MIT per repo `license.txt`; model-weight licence not stated separately). Producer tool: not public.

| File | sha256 (whole file) | Size | Notes |
| --- | --- | --- | --- |
| `vnn_cartoon_data/stylize_cartoon[1.0.0].vnnmodel` | 056552e6e172cbdebc606ee0ec165f55a3fa9b2ddd948f0656ba45638c9567bd | 58,624 | smallest; Metal F16 kernels in tail |
| `vnn_comic_data/stylize_comic[1.0.0].vnnmodel` | eaff416db624ed2f3ebe8e75df13301d3c52763a87010902ff8387a8f971ac42 | 142,402 | |
| `vnn_face_mask_data/face_mask[1.0.0].vnnmodel` | c8c743e7e68bd8c1e767ecac234743b6cd3ae27fdb4c6877ac738f18a60f0168 | 206,368 | ARMv8 F32 kernels in tail |
| `vnn_face278_data/face_mobile[1.0.0].vnnmodel` | - | 2,934,936 | the Netron #1367 sample; not fetched |
| 20 more (24 in total), 0.25 to 11.7 MB | - | - | sizes from the Gitee tree API |

Head-only copies (first 4 KiB) and tail copies (last 4 KiB) are in the scratchpad at
`/tmp/claude-1000/s/807194241304/scratchpad/vnn_samples/`. They are not under PKG and must not be committed.
Raw URL pattern: `https://gitee.com/flyaha/VNN/raw/master/models/<dir>/<name>%5B1.0.0%5D.vnnmodel`.
Gitee ignores HTTP Range on the first request and sends the whole file, but honours suffix ranges (`bytes=-4096`).

## Schema and family
- Schema: **none** (no spec, no converter, closed runtime).
- Netron reader: **no** (magic-only rejection, `view.js:7948`).
- Family: none of the §4 rows fits. `none(custom binary serializer: u64-length-prefixed strings + key/value records)`.
  Closest existing parser to copy: none. Treat it like other hand-written undocumented binaries.

## Identification
- Magic: `2F 4E 00 00` ("/N\0\0") at offset 0. Netron's regex also needs bytes 5..7 = 0 (`view.js:7948`). Confirmed on 3 of 3 samples (E3).
- Cheap structural check (E2, observed on 3 samples): bytes 4..11 are a u64 LE length `n` (7 or 11 observed), followed by `n` ASCII bytes of a module name (`General`, `Face_Parser`). Next come small u32/u64 fields and the u64-length-prefixed string `VNModelInfoArr` (length 14), which is a strong second signal.
- Distinguish from: the Netron regex alone is weak (`/N` plus zeros). Require the `.vnnmodel` extension or the `VNModelInfoArr` string within the first 64 bytes.
- Probe design: Rank.MAGIC when magic plus `VNModelInfoArr` match. Rank.EXTENSION for `.vnnmodel` alone. Weak signals: kernel-name strings ending in `_Metal_*` / `_ARMv8_*` / `_M0` / `_M1`.

## File map
not covered in breadth pass (only head/tail observations, see Inferences).

## Structures
not covered in breadth pass.

## Tensors
not covered in breadth pass. dtype hints come only from kernel names: `F16` (Metal, image layout `C4HW4` / `C8HW8`) and `Float` (ARMv8, `CHW`) (E1).

## Graph
not covered in breadth pass. The tail holds a list of kernel/implementation names such as `Conv2D_K3x3_S1x1_D1x1_G1_ARMv8_CHW_Float_M1`, `Transform_Img_C8HW8_F16_To_Img_C4HW4_F16_Metal_Fallback` and `NonlinearActivation_Img_C4HW4_F16_Metal_M0`, each u64-length-prefixed (E2). This suggests a node list bound to backend-specific kernels, so each file targets one backend.

## Provenance metadata
Strings near the head: the module name (`General`, `Face_Parser`), the record type names `VNModelInfo` / `NetExtraInfo`, and a short decimal string (`62`, `47`, `124`) whose meaning is unknown (E1). The `[1.0.0]` model version appears only in the file name.

## Companion files and dependencies
- `<name>[1.0.0]_process_config.json` (preprocessing; one family spells it `_proceess_config.json`), `<name>[1.0.0]_label.json`, `driving.kps.json`. These are plain JSON siblings in the same directory, named after the model by convention (Gitee tree listing).
- No containers that need a `pparse-cont:` task.

## Schemas
None.

## Inferences
- I1: the magic is `2F 4E 00 00`, and bytes 4..11 are a u64 LE length of the following ASCII name. Evidence: 3/3 samples (`General` len 7 in two, `Face_Parser` len 11 in one) (E3). Counter-check: Netron's regex needs byte 4 = any and bytes 5..7 = 0, which agrees.
- I2: strings are serialised as a u64 LE length plus the bytes, with no terminator. Evidence: `0e00..00 "VNModelInfoArr"`, `0b00..00 "VNModelInfo"`, `0c00..00 "NetExtraInfo"`, `26 00..00` + a 38-char kernel name (E2).
- I3: the tail ends with a kernel-name table followed by zero fill. Evidence: last 4 KiB of 3/3 samples (E2). Whether the zeros are alignment padding is unknown: sizes 58,624 and 206,368 are multiples of 32, but 142,402 is not.
- I4: there is no sign of compression or encryption in the first 4 KiB, which holds readable record names and small integers (E2).

## Open questions / next session
- Decode the record grammar after `VNModelInfoArr` (count fields: u32 or u64?), the `NetExtraInfo` payload (bytes `41 42 0f 00 ...` vs `47 42 0f 00 ...`, perhaps tags `AB`/`GB`?), and where the weight blobs sit.
- Does one file hold several networks (`VNModelInfoArr` = array of model infos)? `face_mobile` vs `face_pc` suggests per-platform variants.
- The original GitHub repo `joyycom/VNN` is 404: are there other mirrors, newer SDK versions or format changes?
- The README credits ncnn / MNN / TNN / ppl.nn: is any of their serializers reused? Nothing seen so far resembles ncnn param or the MNN/TNN FlatBuffers.
- `ident/extensions.py:844-855` should be corrected (name, maintainer, links). That is outside this breadth pass because PKG edits are not allowed.

## Test vectors
not covered in breadth pass.

Priority note: Phase A: status=identified schema=none netron=no samples=public blockers=toolchain:joyy-vnn-sdk(closed,no-spec) family=none(custom u64-length-prefixed KV binary) effort=L
