# FORMAT: safetensors

Status: identified   Updated: 2026-12-04
(identified = one local sample checked: first 4 KiB, the JSON header it announces (39 440 B) and the last 32 B of the file; everything else from sources only)
Blocked: none
Producer(s): Hugging Face `safetensors` library (Rust core with Python bindings; also written by `transformers` `save_pretrained`, `huggingface_hub`, and third-party tools that re-implement the layout)        Extensions: `.safetensors` (shard index: `*.safetensors.index.json`, variants `*.safetensors.index.<variant>.json`)        Backlog: TASK-79

Resolution: "SafeTensors" is a real, single-file, distinct format (`ident/extensions.py:684-696`
lists `.safetensors` and `.safetensors.index.json`; its link list repeats the same URL twice and
its notes are generic, nothing contradicts the sources below). The sharded form is a set of
`.safetensors` files plus one JSON index (a companion-file set), documented in
[FORMAT-transformers.md](FORMAT-transformers.md) (index conventions, loader precedence, variants,
scanner pitfalls); the Flax variant (`metadata.format == "flax"`) is in
[FORMAT-flax.md](FORMAT-flax.md). This doc does not repeat either; it covers the file layout, the
reference validation rules, the dtype list, and the gaps in the existing pparse parser.

What this FORMAT doc adds beyond the existing parser (`lazy/safetensors`, `view/safetensors.py`):
the reference implementation's validation rules (the pparse parser enforces none of them), the
full dtype list (pparse's view knows 10 of 22), the 100 MB header cap, the file-map/coverage
arithmetic, the index-probe defects (verified below), and a first sample check.

## Sources
| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| https://raw.githubusercontent.com/huggingface/safetensors/main/README.md (accessed 2026-12-04) | official | "Format" section l.74-106: 8-byte LE u64 `N`, `N` bytes UTF-8 JSON starting `{` (l.76-78), optional trailing 0x20 padding (l.79), entry shape `{"dtype", "shape", "data_offsets": [BEGIN, END]}` relative to the byte buffer (l.80-82), `__metadata__` string-to-string map only (l.83), duplicate keys disallowed (l.87), byte buffer fully indexed, no holes (l.100-101), little-endian (l.102), C order (l.163), no strides (l.164), empty and rank-0 tensors allowed (l.95-99), header cap 100 MB (l.173), no overlap (l.174-175) | Apache-2.0 (l.194, LICENSE file is Apache 2.0). No format version number is stated anywhere in the README |
| https://raw.githubusercontent.com/huggingface/safetensors/main/safetensors/src/tensor.rs (accessed 2026-12-04, 1876 lines) | official (reference implementation) | `MAX_HEADER_SIZE = 100_000_000` l.12; `read_metadata` l.464-499 (length checks, UTF-8, JSON, whole-file coverage); `Metadata::validate` l.736-773; `UniqueMap` duplicate-key rejection l.622-648; sort by offsets on read l.660-667; writer `prepare` l.222-272 (sort by descending dtype then name l.230-234; pad header to 8 bytes with spaces l.256-258); `Dtype` enum l.917-969 and `bitsize` l.976-1000 | Apache-2.0. Line numbers are of `main` as fetched, not of a tagged release; the release tag was not checked |
| https://github.com/huggingface/safetensors and https://huggingface.co/docs/safetensors/index | official | project and docs home (links from `ident/extensions.py:690-691` and README l.71) | docs site not fetched in this pass |
| `/tmp/claude-1000/s/807194241304/scratchpad/netron/source/safetensors.js` (Netron dd82f5d, 2026-12-03) | RE (viewer) | l.183-199 detection; l.122-145 dtype map; l.30-45 sharded index; registered at `view.js:7292` for `.safetensors`, `.safetensors.index.json`, `safetensors-index.json` | MIT. Netron has a reader, no schema file (none exists) |
| [FORMAT-transformers.md](FORMAT-transformers.md) | repo doc | index JSON, `weight_map`, shard naming, variants, public tiny sharded sample, loader order | linked, not duplicated |
| [FORMAT-flax.md](FORMAT-flax.md) | repo doc | safetensors export of Flax params (`metadata {"format": "flax"}`) | linked |
| pparse code read: `src/thirdparty/pparse/lazy/safetensors/{__init__,state}.py`, `lazy/safetensors/index/{__init__,state}.py`, `view/safetensors.py` | repo | existing parser | see "Existing parser: gaps" |

Notes in `docs/notes/` that mention safetensors (`caps.md:134`, `pytorch-view.md:98,117,275,318`) are
incidental (a CLI example and the PyTorch view's `as_safetensors` export); no safetensors design note.

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| none stated (no version field in the file; README states none) | `safetensors` library: not checked | The reader sorts tensors by `data_offsets` because "previous versions might have a different ordering" (`tensor.rs:660-665`), i.e. older writers emitted other tensor orders. Sub-byte dtypes (F4, F6_*) and F8_E8M0 were added later ("Some smaller than 1 byte dtypes appeared", README l.105); which release added them was not checked | local sample below |

The `Dtype` enum is `#[non_exhaustive]` (`tensor.rs:919`) and "MUST be in increasing alignment
order" (l.917), so new dtypes are inserted by alignment; readers must tolerate unknown dtype
strings (report as unsupported dtype, keep the bytes).

## Samples
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| `tests/data/models/yolo/yolov5su.safetensors` (local, not uploaded) | `94c04eba8af3c6f631b6616ed31ea94098ca80d70538e9f9523d6ba406e0c221` | 18 388 928 B | n/a | converted from Ultralytics `yolov5su.pt` (local sibling file) | unknown (Ultralytics weights are AGPL-3.0 per upstream, not checked here) | unknown converter (no `__metadata__` in the file) |
| `tests/data/models/yolo/yolov5su.safetensors.headers` (local) | not computed | 68 483 B | n/a | a pretty-printed copy of this file's JSON header (first 300 B looked at) | as above | unknown |
| `tests/labs/refonly/do_safetensors_{view,index_parser,index_view}.py` (local scripts, not read) | | | | | | existing lab drivers |

Public samples: the tiny sharded `tiny-random-bert-sharded` repo listed in
[FORMAT-transformers.md](FORMAT-transformers.md) (Samples section; shards 4.2 to 144 KB, plus a
7.8 KB index) and `hf-internal-testing/tiny-random-gpt2` `model.safetensors` (454 KB, file listing
only, not fetched). The 18 MB local sample is over the 5 MB cap for new downloads but is already
on disk. Small files can be produced with the Python `safetensors.torch.save_file` / `numpy.save_file`
(not run in this pass; needs a toolchain outside pparse, used as oracle only per SKILL §5).

## Schema and family
- Schema: none. The "schema" is the prose Format section in the README plus the Rust validation
  code. A JSON-Schema-like description is simple enough to hand-write; nothing to ship.
- Netron reader: yes (`source/safetensors.js`).
- Family (SKILL §4 catalog): "Length-prefixed JSON header + raw data". Existing parser to copy:
  `lazy/safetensors` (it is that row's template). The index half is "Companion-file sets" with
  `lazy/safetensors/index` and a scanner `claim()`.

## Identification
- Magic / signature: none. Bytes 0-7 are a LE u64 header length `N`; byte 8 is `{` (0x7B)
  (README l.76-78; Netron `safetensors.js:188-192`; pparse `probe`, `lazy/safetensors/__init__.py:94-104`). Sample: `N` = 39 440, byte 8 = `{` (E3, see Inferences).
- Cheap structural checks (head only, plus file size):
  1. `8 + N <= file size` (reference: `read_metadata` fails `InvalidHeaderLength` otherwise, `tensor.rs:479-488`).
  2. `N <= 100 000 000` (`tensor.rs:476`). Because the high 4 bytes of `N` are therefore always zero in a valid file, Netron checks bytes 4-7 are 0 (`safetensors.js:191`); this is a strong 8-byte test, implied by the cap.
  3. header bytes 8..8+N are UTF-8 JSON, last non-space byte `}`; trailing bytes are only 0x20 (sample: one trailing space, last non-space byte `}`).
  4. exact size arithmetic, needs the whole header: max `data_offsets` end + 8 + N == file size (`tensor.rs:494-496`). Passes on the sample: 17 300 904 + 1 048 576 = 18 349 480; 18 349 480 + 8 + 39 440 = 18 388 928 = file size.
  Tail check: nothing to find (raw tensor bytes, no trailer). The last 32 B of the sample are tensor data.
- Distinguish from: other u64-length-prefixed files (look at byte 8 `{`); GGUF (`GGUF` magic); NumPy `.npy`/`.npz` (`\x93NUMPY` / `PK`); a git-lfs pointer file named `.safetensors` (text starting `version https://git-lfs...`, per the git-lfs pointer convention also noted in FORMAT-flax.md; its first 8 bytes are ASCII, read as a huge `N`, so checks 1 and 2 reject it); `pytorch_model.bin.index.json` vs `model.safetensors.index.json` (same JSON shape; discriminate by shard name suffix, see FORMAT-transformers.md).
- Probe design: `Rank.STRUCTURE` for (1)+(2)+byte 8 `{` (a missing cap check is the only gap in the existing probe); `Rank.EXTENSION` for `.safetensors`; no `Rank.MAGIC` is possible. Index JSON: `Rank.STRUCTURE` on `"weight_map"` object whose values all end `.safetensors` (as Netron `safetensors.js:14-17`), `Rank.EXTENSION` on the name patterns below.
- Weak signals: the first tensor key and dtype string `"I64"` or `"F16"` right after `{"`; `__metadata__` absent or with `"format":"pt"` (value seen in the public sample header quoted in FORMAT-transformers.md).

## File map
Layout (README l.74-106; `tensor.rs:464-499`), checked on the local sample:
| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0 | 8 | `header_length` N | u64 LE | README l.76; sample N = 39 440 | yes (`state.py: SafetensorsParsingLength`) |
| 8 | N | header | UTF-8 JSON object `{`...`}` then 0x20 padding | README l.77-79; sample ends `}` + 1 space | yes (via `lazy/json`; padding is inside the JSON node, not a named region) |
| 8 + N | max end offset | tensor data | raw LE bytes, C order, tensors packed back-to-back in offset order | README l.81, l.100; `validate` `tensor.rs:742-748` | per-tensor on load; no region accounting |
| 8 + N + max end | 0 | end of file | the reference rejects any trailing byte (`tensor.rs:494-496`) | `read_metadata` | no check in pparse |

Header padding (reference writer, not mandated for readers): JSON text padded with spaces to a
multiple of 8 (`tensor.rs:256-258`), so tensor data starts 8-byte aligned (8 + N is a multiple of 8);
tensors are written sorted by descending dtype alignment then name (`tensor.rs:230-234`), so each
tensor starts aligned to its element size; a reader must not rely on either (README says readers
must not rely on key order, l.88; older files have other orders, `tensor.rs:660-665`). Sample:
N = 39 440 (multiple of 8), 69 `I64` tensors first then 358 `F16` tensors (E3).

## Structures
Header JSON (README l.80-83; `tensor.rs:600-615,908-915`), all facts from the reference:
- Top level: object. Key `__metadata__` is optional, its value a string-to-string map (`HashMap<String,String>`, `tensor.rs:607,615`; README l.83: values must all be strings). Every other key is a tensor name.
- Tensor entry: `dtype` (string from the dtype table), `shape` (array of non-negative integers, usize, may be `[]`), `data_offsets` (array of exactly two non-negative integers `[begin, end]`, `TensorInfo`, `tensor.rs:908-915`).
- No other keys per entry in the reference struct. Whether unknown extra keys inside an entry are tolerated depends on serde settings (no `deny_unknown_fields` seen in the lines read); unconfirmed.
- Extent: header is exactly N bytes; N from the u64.

Validation rules of the reference reader (`read_metadata` and `Metadata::validate`, facts only):
| Rule | Where |
| --- | --- |
| file has at least 8 bytes | `tensor.rs:465-468` |
| `N` fits usize and `N <= 100 000 000` else `HeaderTooLarge` | l.470-478 |
| `8 + N` does not overflow and is within the file | l.480-488 |
| header is valid UTF-8, valid JSON | l.489-491 |
| duplicate keys rejected (also inside `__metadata__`) | l.622-648 |
| tensors sorted by `data_offsets` begin before validation | l.660-667 |
| first tensor starts at 0; every tensor starts exactly where the previous ended; `end >= begin` (no holes, no overlap) | l.739-748 |
| element count x `bitsize` computed with overflow checks; dimensions that are 0 make the tensor empty (0 bytes) | l.752-760 |
| total bits of a tensor must be a multiple of 8 (`MisalignedSlice`; matters for F4/F6) | l.761-763 |
| `end - begin` equals the computed byte size else `TensorInvalidInfo` | l.768-770 |
| last end + 8 + N equals the file length, else `MetadataIncompleteBuffer` ("file not fully covered") | l.494-496 |

## Tensors
- Where metadata lives: the header JSON (above). Where data lives: this file, after the header; `data_offsets` are relative to byte `8 + N`, not to file start (README l.81; pparse `tensor_node_from` adds `8 + header_length`, `lazy/safetensors/__init__.py:87`, and `view/safetensors.py:69`).
- Byte length: `bitsize x product(shape) / 8`, must be integral and equal `end - begin` (rules above). Row-major, little-endian, no strides (README l.102,163-164).
- Quantization: none in the format. Packed sub-byte dtypes F4 (4 bits) and F6_E2M3/F6_E3M2 (6 bits) exist as plain dtypes with `bitsize` 4/6 (`tensor.rs:976-981`); scale tensors are separate named tensors by the producer's convention (unconfirmed, not in the format). `data_offsets` in bytes, so sub-byte tensors must total a whole number of bytes.
- Dtype list from the reference `Dtype` enum (`tensor.rs:920-969`, `bitsize` l.976-1000, string names l.1014-1036); registry mapping (decision-2) is for the shared registry, "Netron" is Netron's `dataType` (`safetensors.js:126-141`):
| JSON dtype | bits | Netron | Notes |
| --- | --- | --- | --- |
| `BOOL` | 8 | boolean | |
| `F4` | 4 | unsupported (throws) | MX FP4; OCP MX spec link in the enum doc comment |
| `F6_E2M3`, `F6_E3M2` | 6 | unsupported | MX FP6 |
| `U8`, `I8` | 8 | uint8, int8 | |
| `F8_E5M2`, `F8_E4M3` | 8 | float8e5m2, float8e4m3fn | Netron maps `F8_E4M3` to `float8e4m3fn` (the "fn" variant); the reference doc comment cites the FP8 paper arXiv 2209.05433, exact finite-value convention unconfirmed |
| `F8_E8M0` | 8 | float8e8m0 | MX scale type |
| `F8_E4M3FNUZ`, `F8_E5M2FNUZ` | 8 | unsupported | arXiv 2206.02915 |
| `I16`, `U16` | 16 | int16, uint16 | |
| `F16`, `BF16` | 16 | float16, bfloat16 | |
| `I32`, `U32`, `F32` | 32 | | |
| `C64` | 64 | unsupported | complex, two 32-bit parts |
| `F64`, `I64`, `U64` | 64 | | |
  22 names in the reference, 16 in Netron, 10 in pparse's view (`STTYPE_STRUCT`, `view/safetensors.py:19-43`: I8..U64, F32, F64; it lacks `F16`, `BF16`, `BOOL`, every F8, F4, F6 and C64). numpy has no native BF16/F8 dtype: the pparse numpy path needs a raw-bytes fallback or a registry-driven dtype.
- Empty tensors (a 0 dim) have `begin == end`; rank-0 shape `[]` is one element (README l.95-99).
- Tensor names are free strings; the dotted-name convention (`model.layers.0.self_attn.q_proj.weight`) is the producers' (PyTorch `state_dict`), not the format's. Netron groups by the prefix before the last `.` (`safetensors.js:69-84`).

## Graph
No graph: only a flat name -> tensor table (Netron makes one `Module` node per dotted prefix,
`safetensors.js:62-120`, with no edges). A pparse Graph view, if any, is the dotted-name tree of
tensors (shared with FORMAT-transformers.md). decision-3: none.

## Provenance metadata
`__metadata__` string map, free-form, optional. The library lets callers pass any strings
(`data_info` argument, `tensor.rs:223,282`); the public sample in FORMAT-transformers.md carries
`{"format":"pt"}` and Flax exports carry `{"format":"flax"}` (FORMAT-flax.md). The local sample has
no `__metadata__` at all. No producer string, version or timestamp is defined by the format.
For a sharded set, `metadata.total_size` / `total_parameters` live in the index JSON, not the shards (FORMAT-transformers.md).

## Companion files and dependencies
- Shard index `<stem>.safetensors.index.json` (or `.index.<variant>.json`) with `weight_map`: tensor name -> shard file name in the same directory. Details, loader order, variants and scanner pitfalls are in FORMAT-transformers.md; not repeated.
- Hugging Face `config.json` / tokenizer files sit beside the weights (FORMAT-transformers.md); safetensors itself needs no companion file.
- pparse-cont: none needed. The container is JSON plus raw bytes, both already handled (`lazy/json`).

## Schemas
None to ship. No schema file exists upstream; nothing under `data/`.

## Existing parser: gaps (read from the PKG, nothing run)
1. Index probe name test (`lazy/safetensors/index/__init__.py:58`) is `endswith(".safetensors.index.json")`. Variants such as `model.safetensors.index.fp32.json` (naming in FORMAT-transformers.md, `modeling_utils.py:886-890`) fail it (verified by reading). They are still caught by the STRUCTURE test at l.56 (`first_byte() == b"{"` and `b'"weight_map"' in sample.head`, with head up to `PROBE_HEAD` = 64 KiB, `lib/identify.py:35`) so they come out as `Rank.STRUCTURE`, not `Rank.EXTENSION`, and only if `weight_map` falls inside the first 64 KiB. For HF-written files `metadata` sorts before `weight_map` (`sort_keys=True`, FORMAT-transformers.md) so this holds unless metadata is huge.
2. Same STRUCTURE test also matches `pytorch_model.bin.index.json` (any JSON with a `weight_map` key; verified by reading). `claim()` (`index/__init__.py:63-84`) then collects its `.bin` shards by name and hands them to the safetensors index parser. Neither the probe nor `claim()` checks that shard names end `.safetensors` (Netron does, `safetensors.js:16`). Also `match_extension` (`index/__init__.py:22-29`) accepts every `.json`.
3. Header-length checks: `probe` (`lazy/safetensors/__init__.py:97-100`) tests `2 <= N`, `8 + N <= size` and byte 8 `{`, but not `N <= 100 000 000`; `match_magic` is a TODO returning False (l.33-36). The state parser (`state.py`, class `SafetensorsParsingLength`) does not check `N` at all (no cap, no check against the file size) before handing the range to `lazy/json`; hostile input per SKILL §1.8.
4. No reference validation is applied (rule table above): no duplicate-key rejection, no contiguity/overlap check, no `size == bitsize x elements` check, no end-of-file coverage check. `partial_ok=True` (`__init__.py:112`) means a truncated file still yields the tensors whose bytes exist, which is the right pparse behaviour, but tensors beyond EOF need an explicit "truncated" state, not a silent short read. `view/safetensors.py:73-74` raises a bare `Exception` on short data.
5. dtype support in the view: 10 of 22 dtypes (see Tensors), no F16/BF16 although those are the most common LLM dtypes; `as_array` uses `struct.unpack`, `as_numpy` a `numpy.frombuffer` over a struct-code map. Unknown dtype raises `KeyError`.
6. `view.metadata()` returns `hdr_map["__metadata__"]` and raises `KeyError` when absent (the local sample has none); marked `# ! UNTESTED` (`view/safetensors.py:121`). `SafeTensorsIndex` is also `# ! UNTESTED` (l.230).
7. Opaque-region accounting: the 8-byte length, header (with padding) and data regions are not exposed as named regions; the data region is the union of the tensor nodes, which the reference guarantees to be gap-free, so coverage can be exact once validation exists. Any holes or trailing bytes in a hostile/non-reference file should become `opaque` regions (decision-1).
8. Index parser: `SafetensorsIndexParsingShards` opens shards relative to the index file or via scan members and dedupes by path (`index/state.py:53-70`); it assumes every `weight_map` value exists and parses (no missing-shard handling beyond the scanner's all-required `claim`).

## Inferences
| Claim | Evidence | Counter-evidence checked |
| --- | --- | --- |
| The local `yolov5su.safetensors` is a reference-layout safetensors file | E3: bytes 0-7 give N = 39 440, byte 8 is `{`, header parsed as JSON (427 keys, no `__metadata__`), tensors contiguous from offset 0 in offset order (tested), last end 18 349 480 + 8 + 39 440 = 18 388 928 = file size, `(8 + N) % 8 == 0`, header ends `}` plus one space, 69 `I64` then 358 `F16` entries | not E4/E5: no tensor data was decoded and no reference library was run; per-tensor `size == bitsize x elements` was not checked |
| The reference writer pads the header to a multiple of 8 and sorts by descending dtype alignment then name | E1 (source `tensor.rs:230-234,256-258`) plus E3 consistency on the sample (padding of 1 space, I64 before F16) | other writers may differ; readers must not rely on it |

Check scope: the first 4 KiB were read, then the 39 440-byte header (the brief says first and
last 4 KiB only; the header read was needed for the offset arithmetic and exceeds that limit), and
the last 4 KiB. No byte of tensor data beyond the last 4 KiB was read.

## Open questions / next session
- Per-tensor size check (`bitsize x elements == end - begin`) over the whole sample; run the reference loader as oracle (SKILL §5) on a small file.
- Which `safetensors` release introduced F8_E8M0, F4/F6 and C64, and whether `safetensors` has a release/format version to record under Versions (tag not checked).
- Whether the reference tolerates unknown keys inside a tensor entry or non-string `__metadata__` values (the README says values must be strings; serde type is `HashMap<String,String>`, so it should fail; unconfirmed).
- Whether non-reference writers (MLX, `safetensors` JS/other ports, llama.cpp converters) emit holes, non-8-aligned data, trailing bytes, or F-dtype names outside the table; check on public samples.
- Convention for packed-quantized models stored as safetensors (GPTQ/AWQ `qweight`, `scales`, `zeros` tensors; FP8 `weight_scale`): sits above the format, belongs to the transformers/quantization config; not researched here.
- Netron's `safetensors.js` accepts `safetensors-index.json` as a name (`view.js:7292`); no producer for that name was found.
- How the `.safetensors.index.json` of the Diffusers and PEFT layouts (`diffusion_pytorch_model.safetensors.index.json`, `adapter_model.safetensors`) differ, if at all (names only; see FORMAT-transformers.md for siblings with no task).

## Test vectors
Sample `yolov5su.safetensors` (E3 above): `header_length` = 39 440; tensor count 427 (69 I64 + 358 F16); first tensor `model.0.bn.num_batches_tracked` I64 `[]` `[0, 8]`; last by offset `model.9.cv2.conv.weight` F16 `[17300904, 18349480]`; data base offset 39 448; `__metadata__` absent; coverage expected 100 % (header 8 + 39 440, data 18 349 480, total 18 388 928). Coverage not measured with pparse in this pass.

Priority note: Phase A: status=identified schema=none netron=yes samples=local blockers=none family=Length-prefixed JSON header + raw data effort=S. Parser exists; the work is validation rules, the full dtype set (BF16/F16/F8/F4/F6/C64), the 100 MB header cap, and the index probe/claim fixes (variant names, `.bin` index misclaim).
