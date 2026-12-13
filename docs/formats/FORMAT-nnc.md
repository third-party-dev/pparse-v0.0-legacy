# FORMAT: nnc

Status: identified   Updated: 2026-12-04
(identified = fingerprint check on one tiny third-party synthetic sample only; no vendor file and no MPEG file was seen)
Blocked: toolchain (MPEG variant needs a DeepCABAC decoder for tensor payloads); proprietary NCP payload (Samsung variant)
Producer(s): (a) Samsung ENN / Exynos AI LiteCore NPU compiler ("NN Container"); (b) Fraunhofer HHI NNCodec (MPEG NNC reference encoder)        Extensions: .nnc        Backlog: TASK-52

Resolution (read this first): **`.nnc` is not one file format.** The task text and the
`nnc` entry in `src/thirdparty/pparse/ident/extensions.py:524-535` describe only one claimant, the MPEG standard
"Neural Network Coding" (ISO/IEC 15938-17). Two unrelated formats use the extension:

1. **Samsung ENN "NN Container" (`ENNC`)**: a FlatBuffers file derived from the TensorFlow Lite
   schema, with file identifier `ENNC` at bytes 4..8, produced by Samsung's NPU compiler for Exynos
   SoCs. This is the only thing Netron associates with `.nnc`: it registers extension `.nnc`
   with no reader (`source/view.js:7348`) and recognises the content patterns `ENNC`/`NNC3` as
   "undocumented NNC data" (`source/view.js:7943`, `source/nnc.js:9`).
2. **MPEG-7 Part 17 NNC bitstream** (what `extensions.py` means): a sequence of size-prefixed bit-packed
   "NNR units" written by NNCodec; it has no magic and the extension is only a recommendation
   (NNCodec usage wiki: "an arbitrary file ending can be used, since it is not strictly specified,
   but it is recommended to use '.nnc'").

It is **not** a duplicate of nnabla (TASK-51): the `nnabla` entry in `ident/extensions.py` lists `.nnp`
(Neural Network Pack), not `.nnc`, and Sony Neural Network Console / nnabla were not found to use `.nnc`
(not researched further). Likewise `kendryte/nncase` (`extensions.py:372`) is unrelated by name only.
`.nnc` as a ccv/libnnc extension was not investigated (open question). The `extensions.py` entry should be
rewritten when a parser lands, and the probe must discriminate the two variants. The
`'NNC3'` Netron pattern is a third, unidentified signature (see Open questions).

Priority note: Phase A: status=identified schema=none netron=yes samples=public blockers=toolchain:deepcabac+proprietary-ncp family=none(.nnc collision: ENNC FlatBuffers vs MPEG NNR units) effort=L

## Sources
| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| `/tmp/claude-1000/s/807194241304/scratchpad/netron` `source/nnc.js` (Netron commit dd82f5d, MIT, accessed 2026-12-04) | RE (other tool's recogniser) | `match()` accepts any `.nnc` and `open()` throws "File contains undocumented NNC data." (l.4-11); there is no parser | Netron has **no** NNC reader; the file is a stub |
| Netron `source/view.js:7348` | RE | `this.register('', ['.cambricon', '.vnnmodel', '.nnc'])`: extension registered with no module | |
| Netron `source/view.js:7656` | RE | FlatBuffers file identifier `ENNC` is labelled "NNC model data" (generic loop over `ORTM`, `TFL3`, `ET12`, `ENNC`, `KaNN`, `CIR0`, ...) | identifier test: `data[0]` in 8..0x28, `data[0]&3==0`, `data[1..3]==0`, id = bytes 4..8 (l.7641-7653, read) |
| Netron `source/view.js:7943` | RE | `undocumented NNC data`: `/^((\xC0\|\xBC)\x0F\x00\x00ENNC\|NNC3)/` i.e. u32 LE `0x0FC0` or `0x0FBC` then `ENNC`, or ASCII `NNC3` | implies real vendor files have a FlatBuffers root offset of 4032/4028 (> the 0x28 limit of the generic test, hence the separate pattern). Origin of `NNC3` unknown |
| https://github.com/mertgoevse-wq/exynova-npu (README.md, docs/NPU_NOTES.md, `ennc_inspect.py`, accessed 2026-12-04; branch `master`) | RE / folklore (new third-party repo, single author, not vendor) | ENNC container description: TFLite-v3-derived FlatBuffer (`ennc_inspect.py:4`), `ENNC` at bytes 4..8 (l.295-297), root fields (version slot 0 l.303, operator_codes slot 1 l.325, description slot 3 l.304, buffers slot 4 l.306), `schema_version = 211`, external page-aligned `Buffer[1]`, payload tensor `NPU_BINARY`, operator `ENN_NPU` code 1013 (l.50), `ENN_NPUOptions` code 127 (l.59, FlexBuffer custom options, l.158), embedded NCP header magics `0x0C0FFEE0` / `0xC0DEC0DE` (l.62-63), NCP header layout (l.218-259) | Apache-2.0 per README; claims about a real Galaxy A56 device are unverified. Treat all ENNC facts as **unconfirmed** except those the fingerprint below reproduced |
| https://github.com/mertgoevse-wq/exynova-npu `examples/add_hw2.nnc` (656 bytes, accessed 2026-12-04) | sample | synthetic ENNC v211 ADD container built by `model_to_nnc.py` | see Samples and Inferences |
| https://soc-developer.semiconductor.samsung.com/global/development/ai-litecore (accessed 2026-12-04) | official | Samsung Exynos Developer Society "AI LiteCore"; search summary says final compiler output is "Samsung's NN Container File" | page is JS-rendered; fetch returned only the title. Not verified on the page itself; SDK terms not read |
| https://hc33.hotchips.org/assets/program/posters/Hotchip%202021%20NPU.PDF.pdf (search summary only, not opened) | official | Samsung NPU poster: NPU compiler turns quantized models into an NNC executable for the ENN user app | unconfirmed; no byte-level content |
| https://blog.longterm.io/samsung_npu.html "Reversing and Exploiting Samsung's Neural Processing Unit" | RE | listed by search as covering the NPU driver/NCP; fetch failed (ECONNRESET), not read | candidate source for NCP layout; next session |
| https://github.com/fraunhoferhhi/nncodec (default branch `master`, accessed 2026-12-04) and wiki https://github.com/fraunhoferhhi/nncodec/wiki/usage | official (reference encoder, Fraunhofer HHI) | MPEG NNC reference implementation; `.nnc` bitstream write/read; framework identifiers | License: Clear BSD (`LICENSE.txt` l.1-10: "Clear BSD License", 2019-2023 Fraunhofer; GitHub reports NOASSERTION) |
| NNCodec `nnc_core/hls/__init__.py` (raw, accessed 2026-12-04) | official | high-level syntax: `NnrUnitType` l.49-56, `nnr_unit_size` l.362-364, `nnr_unit_header` l.366-386, per-unit headers l.388-425, `BitReader` (MSB first) l.191-240 | bit order from `readBit`: `(byte >> bitPos) & 1` with bitPos from 7 down (l.196-201) |
| NNCodec `nnc_core/coder/__init__.py` l.139-160, `nnc_core/coder/syntax_compiler.py:45-55` | official | stream layout written by `encode()`: start unit, MPS, optional TPL, then NDUs; start unit fields | |
| NNCodec `nnc_core/nnr_model/__init__.py:49-56` | official | `TopologyStorageFormat` enum | |
| https://www.iso.org/standard/85545.html (search result, not opened) | official | ISO/IEC 15938-17:2024 (2nd edition); spec is paywalled | the standard text was not read |
| https://ieeexplore.ieee.org/document/9478787/ "Overview of the Neural Network Compression and Representation (NNR) Standard" (search result, not opened) | official/academic | overview of NNR high-level syntax | not read |

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| ENNC `schema_version = 211` (root slot 0) | Samsung ENN framework 2.3.30 (per exynova-npu README, unconfirmed); NCP header `hdr_version=26` (v26, v27 mentioned at `ennc_inspect.py:219`) | not documented | add_hw2.nnc (version 211 read on bytes) |
| `NNC3` signature | unknown | unknown | none |
| MPEG NNC: ISO/IEC 15938-17, 2nd edition published 2024 (iso.org page title; 1st edition date not checked) | NNCodec (2019-2023 copyright; last push 2025-07-01 per GitHub API) | `general_profile_idc` "Not yet specified!" (`hls/__init__.py:389`) | none public |

## Samples
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| add_hw2.nnc (ENNC; downloaded to `/tmp/claude-1000/s/807194241304/scratchpad/nnc-dl/add_hw2.nnc`, not in PKG) | ab0d59fb9f5fcbcbda0d6f111376767f3715102f5d23d0853034ac39804073f4 | 656 | schema_version 211 | https://raw.githubusercontent.com/mertgoevse-wq/exynova-npu/master/examples/add_hw2.nnc | Apache-2.0 per README | `python model_to_nnc.py build-add-nnc examples/add_hw2.nnc --target-hw 2` (README install section). **Synthetic**: description string `ExyNova ENNC v211 ADD TargetHw=2`; not a Samsung vendor model, no NPU payload |
| MPEG NNC sample | - | - | - | none public found. Producible with NNCodec (its repo ships `example/squeezenet1_1_pytorch_zoo.pt`, 4,952,086 bytes, not downloaded: needs deepCABAC native build) | | |
| Samsung vendor `.nnc` (e.g. `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc`) | - | - | - | stated to ship inside an Android APK (README); not redistributed, not obtained | | |
| Local PKG samples | - | - | - | `find tests -iname '*.nnc'` found none | | |

## Schema and family
- Schema: **none**. ENNC: no public schema found; it is described as TFLite-v3-derived
  (`ennc_inspect.py:4`), and slots 0/1/3/4 of the root table follow the TFLite `Model` order
  (version, operator_codes, subgraphs, description, buffers). pparse already ships the TFLite schema
  (`src/thirdparty/pparse/data/fbs/tflite/schema.fbs`, `schema.json`). MPEG NNC: the normative spec is ISO
  (paywalled); the reference encoder's Python bit syntax is Clear-BSD and could be used as a reference, not shipped.
- Netron reader: **no** (stub that refuses, `source/nnc.js`); identification patterns only.
- Family (SKILL §4): variant (a) ENNC = FlatBuffers (copy `lazy/flatbuffers`, TFLite schema; identifier `ENNC`
  instead of `TFL3`, plus FlexBuffer custom options and opaque NCP buffer). Variant (b) MPEG = none of the rows
  (size-prefixed bit-packed units with arithmetic-coded payloads; closest in spirit to "Partitioned
  proprietary container" for the unit walk).

## Identification
- Magic / signature (ENNC): u32 LE FlatBuffers root offset at 0, ASCII `ENNC` at bytes 4..8 (E3 on one synthetic
  sample: root=0x1c, vtable in range, version slot = 211; see Inferences). Netron expects root offset
  `0x0FC0` or `0x0FBC` on real files (view.js:7943, unconfirmed on bytes).
- Magic (MPEG NNC): **none**. The stream starts with the start unit; from `compile_start_unit(0)` and the
  size/header syntax the NNCodec output should begin `00 04 02 00` (size field flag=0, 15-bit size=4 including
  the size field; header byte = type 0<<2 | independently_decodable 1<<1 | partial_counter_present 0; then
  `general_profile_idc` 0). **Derived from source, not seen on bytes** (E1).
- Cheap structural checks (<=4 KiB head): ENNC: bytes 4..8 == `ENNC`, root offset 4-aligned and < file size, vtable
  at `root - i32(root)` in range, vtable size even. MPEG: walk units: read 1 flag bit + 15 or 31 bit size
  (size counts its own bytes), 6-bit type 0..6, require unit sizes to tile the file and type sequence STR, MPS,
  [TPL], NDU*.
- Distinguish from: TFLite (`TFL3`), Circle (`CIR0`), other FlatBuffers files with a 4-byte identifier at 4
  (FORMAT-circle.md, FORMAT-kann.md); an NNC3 file by ASCII magic at 0; MPEG vs ENNC by "bytes 4..8 == ENNC" first.
- Probe design: ENNC `Rank.MAGIC` on identifier at 4 plus structure check; MPEG `Rank.STRUCTURE` (unit tiling) gated
  on extension `.nnc`; weak signals: extension `.nnc`, first two bytes `00 xx` for a short start unit.

## File map
Not covered in breadth pass (ENNC layout partially stated by the exynova-npu inspector only: FlatBuffer
region, then an external NCP v26 payload at `(len(flatbuffer)+4095) & ~4095`, unconfirmed; the 656-byte
sample has no payload).

## Structures
Not covered in breadth pass. Pointers: ENNC root table slots (`ennc_inspect.py:300-325`), `Buffer` external
`offset` slot 1 u64 / `size` slot 2 u64 (README, unconfirmed), NCP header (`ennc_inspect.py:218-259`: magic1,
hdr_version, hdr_size, intrinsic_ver, abi_ver, name[20], 29 u32 fields at +40, magic2 at +0xC4). MPEG unit
types (NNCodec `hls/__init__.py:49-56`): 0 STR (start), 1 MPS (model parameter set), 2 LPS (layer parameter
set), 3 TPL (topology), 4 QNT (quantization), 5 NDU (compressed data), 6 AGG (aggregate); NDU payload types
0 INT (not implemented), 1 FLOAT, 2 RAW_FLOAT, 3 BLOCK (l.64-69); topology formats 0 UNREC, 1 NNEF, 2 ONNX,
3 PYT, 4 TEF, 5 PRUN, 6 REFLIST. All unconfirmed against the ISO text.

## Tensors
Not covered in breadth pass. Notes: ENNC tensors are TFLite-style (`Tensor` table in subgraphs; NPU-compiled
models carry an `NPU_BINARY` tensor whose buffer is the opaque NCP program, README, unconfirmed). MPEG NNC
carries tensor weights inside NDUs as DeepCABAC arithmetic-coded levels with per-layer quantization (codebook /
uniform / integer approximators in NNCodec `nnc_core/approximator/`); `RAW_FLOAT` payloads are plain float32
(`hls/__init__.py:698-699`). MPEG streams carry parameter *ids/shapes* and an optional embedded topology
(PyTorch/TF/ONNX/NNEF blob), not an operator graph of their own.

## Graph
Not covered in breadth pass. ENNC: TFLite-style subgraphs/operators with custom op `ENN_NPU` (1013). MPEG: no
native graph; topology unit embeds a foreign model container (storage formats above).

## Provenance metadata
Not covered in breadth pass. ENNC: `description` string (sample: `ExyNova ENNC v211 ADD TargetHw=2`),
`ENN_NPUOptions` FlexBuffer keys such as `NCP_VERSION`, `BINARY_NAME` (`ennc_inspect.py:431-436, 513`), NCP
`model_name`.

## Companion files and dependencies
None known. Containers without a pparse parser: none needed (FlatBuffers and FlexBuffers parsers exist, the
latter for the custom options, see [FORMAT-flexbuffers.md](FORMAT-flexbuffers.md); the DeepCABAC arithmetic
codec is an encoding, not a container type).

## Schemas
None shipped. Candidate: reuse `data/fbs/tflite/schema.fbs` with identifier `ENNC` once a real vendor file shows
the root table is TFLite-compatible.

## Inferences
| Claim | Evidence | Level | Counter-evidence checked |
| --- | --- | --- | --- |
| `add_hw2.nnc` (656 B, whole file = first 4 KiB) is a FlatBuffers file with identifier `ENNC` | bytes `1c 00 00 00 45 4e 4e 43`: root offset 0x1c, id `ENNC`; root table vtable at `root - i32(root)` has vsize 18, tsize 24, slots `[4,8,12,16,20,0,0]` (all within table); version slot 0 reads u32 = **211**, equal to the value the README states for ENNC v211 | E3 (value found independently of the identifier) | Only a synthetic file made by the same third-party tool; this confirms the tool's self-description, **not** that vendor files match. Printable strings: `ENNC`, `ExyNova ENNC v211 ADD TargetHw=2`, `main`, `output_add`, `input_y`, `input_x` |
| Netron's `NNC3` / `0x0FC0..ENNC` patterns match real vendor files | none on bytes | E0 | sample root offset is 0x1c, so Netron's `undocumented NNC data` regex would **not** match it (it would only be caught by the generic identifier loop, view.js:7656) |
| MPEG NNC start unit is `00 04 02 00` | derived from `compile_start_unit` + `BitReader` MSB-first | E1 | no sample |

## Open questions / next session
- Obtain a real vendor `.nnc` (APK of a Samsung/ENN sample app; check redistribution licence) and test the
  `0x0FC0` root offset, `schema_version`, and where the NCP payload sits. Verify `NNC3` (maybe an older NN Container
  version or another vendor; no source found) and whether it is a different layout.
- Read https://blog.longterm.io/samsung_npu.html and the Samsung kernel `drivers/vision/npu` NCP structs for NCP layout
  (fetch failed this pass).
- Check the ISO/IEC 15938-17 text or the MPEG reference software for the normative syntax; confirm the NNCodec
  unit header with a real bitstream (build NNCodec with deepCABAC in a venv; sample budget 5 MB, squeezenet `.pt`
  is 4.95 MB alone).
- Check whether ccv/libnnc or any other tool writes `.nnc` files (not researched).
- Decide whether TASK-52 should be split into `nnc-ennc` (Samsung) and `nnc-mpeg` tasks; both share only the extension.
- Siblings with no task: Samsung ONE `.circle` is documented in FORMAT-circle.md; the newer Samsung Exynos AI Studio
  formats (`CNNX`, `SNC` per a Samsung blog search summary) are unresearched.

## Test vectors
`add_hw2.nnc` (synthetic ENNC): size 656; `bytes[4:8] == b"ENNC"`; root offset 0x1c; root vtable slots
`[4,8,12,16,20,0,0]`; version 211; strings listed above. Tensor/op counts not extracted (not needed in this
pass). Coverage not measured.
