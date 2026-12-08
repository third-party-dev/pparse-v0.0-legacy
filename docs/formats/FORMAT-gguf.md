# FORMAT: gguf

Status: identified   Updated: 2026-12-04
(identified = header confirmed on the first 4 KiB of one public sample (stories260K); everything else from sources only)
Blocked: none (pparse parser exists in `lazy/gguf`, untested, with known bugs; no missing container)
Producer(s): llama.cpp (`convert_hf_to_gguf.py`, `llama-quantize`, `llama-gguf-split`), ggml `gguf.cpp` writer, `gguf-py` (pip `gguf`), many third-party quantizers (unsloth, bartowski, ...)        Extensions: .gguf (split shards `<prefix>-00001-of-0000N.gguf`)        Backlog: TASK-75

Resolution: nothing ambiguous. `ident/extensions.py:289-302` is right on extension and magic but
vague ("optimized for memory-mapped loading and quantization"); the commented regex there
(`/^GGUF/`) matches the real magic. Link there is `ggerganov/ggml`; the repository now lives at
`ggml-org/ggml` (same project). Sibling artifacts that are *also* `.gguf`: multimodal projector
sidecars (`mmproj-*.gguf`), MTP draft heads (`mtp-*.gguf`), LoRA adapters, vocab-only files
(`gguf.md` naming section, l.23-60): all use the same container, only the metadata differs.

Existing pparse support, and what this doc adds, is in "Existing pparse parser" below.

## Sources
| Source | Kind | Covers | Notes |
| --- | --- | --- | --- |
| https://raw.githubusercontent.com/ggml-org/ggml/master/docs/gguf.md (accessed 2026-12-04; local copy line numbers) | official spec | header, value types, strings/arrays, tensor info, alignment, endianness (l.147-151), version history (l.770-786), standard `general.*`/`<arch>.*`/`tokenizer.*` keys, file naming (l.23-60) | repo license MIT ("Copyright (c) 2023-2026 The ggml authors"). Spec text lags the code (see Inferences/Open questions). Master is a moving target: spec now lists ggml_type up to 43 |
| https://raw.githubusercontent.com/ggml-org/ggml/master/src/gguf.cpp (accessed 2026-12-04) | official reference reader/writer | what the loader really enforces: version checks l.475-500, header counts l.505-526, key dedupe l.536-562, alignment check l.608-621, tensor-info checks l.625-765, data start l.777-781, offset tiling check l.786-815, limits l.20-21 | MIT. Highest-reliability source for hostile-input rules |
| https://raw.githubusercontent.com/ggml-org/ggml/master/include/gguf.h (accessed 2026-12-04) | official | `GGUF_MAGIC "GGUF"` l.42, `GGUF_VERSION 3` l.43, `GGUF_KEY_GENERAL_ALIGNMENT` l.45, `GGUF_DEFAULT_ALIGNMENT 32` l.47, `enum gguf_type` l.54 | MIT |
| https://raw.githubusercontent.com/ggml-org/ggml/master/include/ggml.h (accessed 2026-12-04) | official | `enum ggml_type` l.218-264 (authoritative per gguf.md), `GGML_MAX_DIMS 4` l.49, `GGML_MAX_NAME 64` l.55-56 | MIT |
| https://raw.githubusercontent.com/ggml-org/ggml/master/src/ggml-common.h (accessed 2026-12-04) | official | every `block_*` struct with `static_assert(sizeof(...))` (l.180-460): block element count and byte size | MIT. Source of the quant table below |
| https://raw.githubusercontent.com/ggml-org/ggml/master/src/ggml.c (accessed 2026-12-04) | official | type traits table (`.blck_size`, `.type_size`, `.is_quantized`), e.g. i8 l.642, q1_0 l.686, mxfp4 l.761, nvfp4 l.769, f8_e4m3 l.777 | MIT |
| https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-arch.cpp (l.419-421), `src/llama.cpp` (l.538-552), `tools/gguf-split/gguf-split.cpp` (l.236-246, 459-463) (accessed 2026-12-04) | official | split files: keys `split.no` (u16, zero-based), `split.count` (u16), `split.tensors.count` (i32); file name `"%s-%05d-of-%05d.gguf"` with `split_no + 1`; only the first shard carries the full model KV set | MIT. The ggml spec does **not** define `split.*` |
| Netron `source/gguf.js` (+ `source/gguf-metadata.json`) (local checkout dd82f5d, accessed 2026-12-04) | third-party reader | independent reader: `Reader.open` l.783-791, `read` l.797-840, `tensor()` l.975-986, `value()` l.958-973, quant table `gguf.QuantizationType` l.1007-1049 | Netron MIT (Lutz Roeder). Only versions >= 2 get tensors (l.809); no split, no nested arrays, quant table stops at 41 |
| https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf (first and last 4 KiB only, accessed 2026-12-04) | sample | fingerprint check | see Samples |
| `src/thirdparty/pparse/lazy/gguf/{__init__,meta,state}.py`, `view/gguf_UNTESTED.py`, `ident/extensions.py:289-302` | existing code | current pparse parser | read as allowed for this format |

Netron reader: **yes** (`source/gguf.js`). It is mostly an LLM-graph synthesiser: from `<arch>.block_count` and tensor names it builds a block diagram (l.1195 onward, `gguf.Context`). No graph exists in the file.

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| 1 | early llama.cpp GGUF (2023) | initial; counts/lengths are u32 (implied by v2 change text, gguf.md l.786) | none; **current ggml refuses v1** (`gguf.cpp:493-495`), Netron reads only the header (`gguf.js:809`) |
| 2 | llama.cpp 2023 | "most countable values (lengths, etc.)" u32 -> u64 (gguf.md l.778-783) | none local |
| 3 | current (`GGUF_VERSION 3`, gguf.h:43) | adds big-endian support (gguf.md l.774-776, 290-296) | stories260K (v3, fingerprint check) |

Exactly which fields were u32 in v1 (counts, string lengths, array counts, n_dims, dims; tensor `offset`?) is not stated by the spec: unconfirmed, see Open questions. Version must be non-zero; versions above 3 are rejected by ggml (`gguf.cpp:476, 497-500`).

Quant scheme versioning is separate: `general.quantization_version` (u32, required if any tensor is quantized, gguf.md l.389).

## Samples
| File | sha256 | Size | Version | Source | License | Produced by |
| --- | --- | --- | --- | --- | --- | --- |
| `stories260K.gguf` | not computed (only head/tail 4 KiB read) | 1,185,376 bytes (Content-Length) | 3 (48 tensors, 19 KV) | https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf | not checked (Karpathy llama2.c stories model, converted by llama.cpp; check model card) | llama.cpp converter (inferred from path; not verified) |
| local samples | - | - | - | `find tests -iname "*.gguf*"` under PKG: none | - | - |

Small public samples to fetch in Phase B (not downloaded now): other `ggml-org/models` tinyllamas, `ggml-org/gemma-*` etc. are large; `gguf-py` can write a tiny synthetic file in seconds (`gguf.GGUFWriter`) and is the best source of controlled v3 samples including each quant type (via `gguf.quants`). Split shards can be produced from any small sample with `llama-gguf-split --split-max-tensors 8`.

## Schema and family
- Schema: none needed, and none exists. The format is hand-specified (gguf.md); ggml `gguf.cpp` is the executable spec. No `.proto`/`.fbs`. Nothing to ship except small constant tables (value types, ggml_type table).
- Netron reader: yes (`source/gguf.js`).
- Family (SKILL §4): **Magic + KV metadata + tensor-info table + aligned data**; parser to copy is `lazy/gguf` itself (SKILL §9 flags it as a layout reference, not a state-structure template). Closest sibling for the resumable loop shape: `lazy/safetensors`.

## Identification
- Magic: bytes `47 47 55 46` = `GGUF` at offset 0 (gguf.md l.283-288: u32, `0x47 0x47 0x55 0x46`; `gguf.cpp:447-466` compares 4 bytes; Netron `gguf.js:787`). Evidence E3 (spec + code + 1 sample).
- Cheap structural checks (<= 4 KiB head): `u32 version` at 4 in {1,2,3} (non-zero, <= 3; byte-swapped files read as `0x03000000`, whose low 16 bits are zero, which is how ggml detects "other endianness", `gguf.cpp:482-491`); for v>=2, `u64 tensor_count` at 8 and `u64 metadata_kv_count` at 16, then the first KV. Plausibility bounds from ggml: counts < `SIZE_MAX/sizeof(...)` (l.505-523), key string length <= 65535 per spec (gguf.md) and any string <= 1 GiB (`GGUF_MAX_STRING_LENGTH`, gguf.cpp:20), array element count <= 2^30 (gguf.cpp:21). Fingerprint check below.
- **The 4 KiB head is usually NOT enough to reach the tensor-info table**: in stories260K the head ended inside the first KV (the 512-entry `tokenizer.ggml.tokens` array). For real LLMs the token array is hundreds of thousands of strings (MiBs). Probe can only be MAGIC + version/count sanity; full structure needs a streaming parse. Tail: no footer or checksum; the last 4 KiB is raw tensor data (floats in the sample).
- Distinguish from: GGML/GGMF/GGJT legacy llama.cpp formats (different magics `ggml`/`ggmf`/`ggjt`; unversioned or unaligned; gguf.md l.796-799 "Historical State of Affairs"; unconfirmed byte values), safetensors (u64 length then `{`), other "magic + KV" files.
- Probe design: `Rank.MAGIC` on `GGUF` is already unambiguous (current probe `lazy/gguf/__init__.py:68-72`). Optional weak signals: version in 1..3, extension `.gguf`, shard-name regex `-\d{5}-of-\d{5}\.gguf$`.

## File map
Layout from spec (gguf.md l.147-370) and reader (`gguf.cpp`); sizes marked "n" are derived from counts. No offsets of a whole file were verified except the header.
| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0 | 4 | magic | `GGUF` | E3 (sample) | yes |
| 4 | 4 | version | u32 (1,2,3) | E3 (sample: 3) | yes |
| 8 | 8 (v>=2) | tensor_count | u64 | E3 (sample: 48) | yes |
| 16 | 8 (v>=2) | metadata_kv_count | u64 | E3 (sample: 19) | yes |
| 24 | n | metadata KVs | key string, u32 value_type, value | E1 (sample first KV) | yes (non-resumable) |
| after KVs | n | tensor infos | name string, u32 n_dims, u64 dims[n_dims], u32 ggml_type, u64 offset | spec only | yes (non-resumable) |
| after infos | 0..ALIGNMENT-1 | padding | `0x00`, to multiple of ALIGNMENT, measured from the start of the GGUF data (`gguf.cpp:353, 777`) | spec | implicit |
| data_start | sum of padded tensor sizes | tensor_data | each tensor at `data_start + offset`, offsets aligned, gaps zero | spec; ggml requires offsets dense: `ti.offset == running padded size` (`gguf.cpp:791`) | tensor nodes only |

Coverage note (decision-1): because ggml demands that tensor offsets tile the data section exactly in info order, a parser can treat inter-tensor gaps as named padding and compute `data_size = sum(pad(nbytes))`; file size should equal `data_start + data_size` for an untruncated file (E3 candidate, to verify on bytes). Anything after that, or non-tiling offsets from other writers, becomes an opaque trailing region.

## Structures
All from gguf.md, unconfirmed on bytes unless marked.
- **gguf_string**: u64 length (u32 in v1, unconfirmed) + UTF-8 bytes, not NUL-terminated (spec). Max 1 GiB in ggml (gguf.cpp:20).
- **Metadata KV**: key (ASCII, lower_snake_case `.`-separated, <= 65535 bytes, spec) + `u32 value_type` + value. Duplicate keys rejected by ggml (gguf.cpp:561). Value types (gguf.md, same numbers in Netron `gguf.js:995-1005` and pparse `meta.py:103-116`): 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool (1 byte), 8 string, 9 array, 10 u64, 11 i64, 12 f64 (13 types, `GGUF_TYPE_COUNT == 13`, gguf.cpp:109).
- **Array**: `u32 element_type`, `u64 count`, elements (spec: may nest, any element type incl. array/string). Netron does not support nested arrays (`gguf.js:963-966` reads scalars only).
- **Tensor info**: name (string, < 64 bytes in ggml since `length >= GGML_MAX_NAME(64)` is an error, gguf.cpp:648; spec says "at most 64"), `u32 n_dims` (<= 4, `GGML_MAX_DIMS`, gguf.cpp:670), `u64 dims[n_dims]`, `u32 type` (< `GGML_TYPE_COUNT`, gguf.cpp:726), `u64 offset` (relative to data start, multiple of ALIGNMENT). **dims[0] is the innermost (contiguous) dimension (ggml `ne[0]`)**, i.e. reversed relative to NumPy/PyTorch shape (the pparse view already reverses, `view/gguf_UNTESTED.py:50`). ggml requires `dims[0] % block_size == 0` (gguf.cpp:738) and rejects duplicate names and NUL in names.
- **Alignment**: `general.alignment` (u32, default 32). Spec says "multiple of 8" (gguf.md l.390) but ggml enforces **power of 2, non-zero** (gguf.cpp:618): follow the code, flag the contradiction. Padding is relative to the GGUF start, not necessarily the file start (gguf.cpp:353 comment), which matters for GGUF embedded in other containers (pparse already handles via `source_window`).
- **Endianness**: little-endian by default; big-endian files exist (v3), "no way to determine" per spec (l.151) except the version-field heuristic in ggml (gguf.cpp:482-491). All values incl. tensor data are swapped.

## Tensors
- Metadata in the tensor-info table (above), data in the same file after alignment padding; for split models the tensors are distributed over shards and each shard's table lists only its own tensors (`split.tensors.count` is the total, gguf-split.cpp:245).
- Byte length: `nbytes = (prod(dims) / block_size) * type_size` (ggml computes via `nb[1] = type_size * ne[0] / blck`, gguf.cpp:754; Netron `gguf.js:830-831`). Check `dims[0] % block_size == 0` first.
- dtype registry input (decision-2): the full table of the `ggml_type` enum with block sizes follows. All sizes derive from the `static_assert`s in `ggml-common.h` (access 2026-12-04), cross-checked with ggml.c type traits (blck/type size) for the newer types and with Netron's table for 0-41. Enum values 4,5 (Q4_2/Q4_3), 31-33 (Q4_0_4_4/4_8/8_8), 36-38 (IQ4_NL_*) are **removed** from `ggml.h`, but Netron still lists them as deprecated; old files may contain them (unconfirmed).

| id | name | elems/block | bytes/block | block layout (ggml-common.h) | pparse `meta.py` |
| --- | --- | --- | --- | --- | --- |
| 0 | F32 | 1 | 4 | float | ok |
| 1 | F16 | 1 | 2 | IEEE half | ok |
| 2 | Q4_0 | 32 | 18 | half d; u8 qs[16] (4-bit) | ok |
| 3 | Q4_1 | 32 | 20 | half d, m; u8 qs[16] | ok |
| 6 | Q5_0 | 32 | 22 | half d; u8 qh[4]; u8 qs[16] | ok |
| 7 | Q5_1 | 32 | 24 | half d, m; qh[4]; qs[16] | ok |
| 8 | Q8_0 | 32 | 34 | half d; i8 qs[32] | ok |
| 9 | Q8_1 | 32 | 36 | half d, s; i8 qs[32] | ok |
| 10 | Q2_K | 256 | 84 | u8 scales[16]; qs[64]; half d, dmin | ok |
| 11 | Q3_K | 256 | 110 | hmask[32]; qs[64]; scales[12]; half d | ok |
| 12 | Q4_K | 256 | 144 | half d, dmin; scales[12]; qs[128] | ok |
| 13 | Q5_K | 256 | 176 | half d, dmin; scales[12]; qh[32]; qs[128] | ok |
| 14 | Q6_K | 256 | 210 | ql[128]; qh[64]; i8 scales[16]; half d | ok |
| 15 | Q8_K | 256 | 292 | float d; i8 qs[256]; i16 bsums[16] | ok |
| 16 | IQ2_XXS | 256 | 66 | half d; u16 qs[32] | ok |
| 17 | IQ2_XS | 256 | 74 | half d; u16 qs[32]; u8 scales[8] | ok |
| 18 | IQ3_XXS | 256 | 98 | half d; u8 qs[96] | ok |
| 19 | IQ1_S | 256 | 50 | half d; u8 qs[32]; u16 qh[8] | **wrong (58)** |
| 20 | IQ4_NL | 32 | 18 | half d; qs[16] | ok |
| 21 | IQ3_S | 256 | 110 | half d; qs[64]; qh[8]; signs[32]; scales[4] | **wrong (106)** |
| 22 | IQ2_S | 256 | 82 | half d; qs[64]; qh[8]; scales[8] | ok |
| 23 | IQ4_XS | 256 | 136 | half d; u16 scales_h; scales_l[4]; qs[128] | ok |
| 24-27 | I8 I16 I32 I64 | 1 | 1,2,4,8 | plain ints | ok |
| 28 | F64 | 1 | 8 | double | ok |
| 29 | IQ1_M | 256 | 56 | qs[32]; qh[16]; scales[8] (no `d` field: scale packed in scales) | ok |
| 30 | BF16 | 1 | 2 | bfloat16 | ok |
| 34 | TQ1_0 | 256 | 54 | qs[48] (5 trits/byte); qh[4]; half d | ok |
| 35 | TQ2_0 | 256 | 66 | qs[64] (2 bit); half d | ok |
| 39 | MXFP4 | 32 | 17 | u8 e (E8M0 scale); qs[16] (E2M1) | **missing** |
| 40 | NVFP4 | 64 | 36 | u8 d[4] (UE4M3, per 16 elems); qs[32] (E2M1) | **missing** |
| 41 | Q1_0 | 128 | 18 | half d; qs[16] (1 bit) | **missing** |
| 42 | Q2_0 | 64 | 18 | half d; qs[16] (2 bit) | **missing** |
| 43 | F8_E4M3 | 1 | 1 | fp8 E4M3 (type traits ggml.c:777-783) | **missing** |

Notes for the registry: (a) "half" = IEEE binary16 (`ggml_half`); (b) all K-quants and IQ types use super-blocks of `QK_K = 256` (ggml-common.h:89); (c) NVFP4 and F8_E4M3 and Q1_0/Q2_0 are in current master only (the enum goes to `GGML_TYPE_COUNT = 44`), so a fixed table goes stale: the parser should report an unknown `ggml_type` as an opaque tensor with unknown length rather than fail; (d) ggml's loader hard-fails on type >= COUNT (gguf.cpp:726); (e) the quantisation *scheme* name per file is only a hint in `general.file_type` (gguf.md, enum 0-18 + extensions), the real per-tensor type is in the info table (files are usually mixed, e.g. Q4_K_M uses Q6_K for some tensors).
Dequantising is out of scope for pparse; tensor "data" is bytes + (block_size, type_size).

## Graph
No graph is stored. Architecture is `general.architecture` (string) plus `<arch>.*` hyper-parameters and the tensor names (`blk.N.attn_q.weight`, ...); the runtime (llama.cpp) hard-codes the graph per architecture. Netron synthesises a block diagram from this (`gguf.js` `Context`, `gguf-metadata.json`). For decision-3 treat GGUF as "no graph; tensor table + KV metadata only", optionally with a derived, clearly-marked layer view.

## Provenance metadata
In KVs (gguf.md): `general.name`, `.author`, `.version`, `.organization`, `.finetune`, `.basename`, `.description`, `.quantized_by`, `.size_label`, `.license` (+`.name`, `.link`), `.url`, `.doi`, `.uuid`, `.repo_url`, `.tags`, `.languages`, `.datasets`, `.file_type`, `general.source.*`, `general.base_model.*`; `general.architecture`, `general.quantization_version`, `general.alignment` are structural. Tokenizer data: `tokenizer.ggml.*`, `tokenizer.chat_template`, `tokenizer.huggingface.json`. Producer-tool strings are not mandated by the spec (no `general.generator` key listed in the digest read; unconfirmed).

## Companion files and dependencies
- **Split models**: shards `<prefix>-00001-of-0000N.gguf` (`%s-%05d-of-%05d.gguf`, shard number starts at 1, llama.cpp `src/llama.cpp:545-552`; gguf.md l.50-56). Each shard is a complete standalone GGUF container with its own header, KV and tensor table; keys `split.no` (u16, zero-based), `split.count` (u16), `split.tensors.count` (i32) (llama-arch.cpp:419-421, gguf-split.cpp:243-245). Only shard 1 has the model KVs (gguf-split.cpp:239-241). A pparse companion-file claim (scanner `Claim`) can group shards by regex + `split.count`. Tensors of shard k are not found in shard 1.
- **Sidecars**: `mmproj-*.gguf` (vision/audio projector), `mtp-*.gguf` (speculative draft head), LoRA adapters (`Type=LoRA`), vocab-only files (`Type=vocab`) (gguf.md l.23-48); link by name and `general.architecture`/`base_model` only, no hard reference.
- No container beyond the file itself: **no `pparse-cont:` task needed** (pparse reads raw files). GGUF may live inside tar/zip or a Hugging Face cache blob, which pparse's `source_window` handling already covers.

## Schemas
None to ship. Constant tables only (value-type enum, ggml_type table above) in `lazy/gguf/meta.py`.

## Existing pparse parser: what exists and what this doc adds
Existing (`lazy/gguf/{__init__,meta,state}.py`, `view/gguf_UNTESTED.py`, marker file `lazy/gguf/UNTESTED`): header, KV and tensor-info reading for v1-3, recursive arrays, alignment from `general.alignment`, per-tensor unloaded data nodes at `data_start + offset`, view with numpy for plain dtypes.

What the FORMAT doc adds beyond the parser:
1. **Quant table corrections and gaps**: `meta.py` has wrong block sizes for IQ1_S (58, should be 50) and IQ3_S (106, should be 110), and lacks ids 39-43 (MXFP4, NVFP4, Q1_0, Q2_0, F8_E4M3); the enum is moving (COUNT=44). All other entries match `ggml-common.h`.
2. **Hostile-input rules from ggml** that the parser lacks: array count <= 2^30, string <= 1 GiB, key <= 65535, name < 64, n_dims <= 4, duplicate key / tensor-name rejection (the parser's name-keyed dict silently drops duplicates), `dims[0] % block_size == 0` (parser does floor division, `state.py:402`), type < COUNT, alignment power of 2 (parser accepts anything), offsets dense/tiling, nbytes overflow. The parser trusts `tensor_count`, `metadata_count` and array lengths (loops over untrusted counts, `state.py:313, 347, 420`).
3. **Known parser defects (SKILL §9 plus new)**: `Ggug.VT_STRUCT` typo (`state.py:314`), `n_blocks` vs `nblocks` (`state.py:402-403`), metadata/tensor-info loops not resumable, `data_start` inline; additionally (new here) tensor `offset` is always read as u64 even for v1 (`state.py:353`; v1 width unconfirmed), no big-endian handling (`state.py` uses `<` only), view typo `raiseValueError` (`view/gguf_UNTESTED.py:102`), no region/coverage output.
4. **Split-file model** (`split.*` keys, naming), which the parser ignores, and the fact that ggml itself rejects v1 and that Netron skips v1 tensors (so v1 support may be speculative).
5. **Padding/coverage facts** for decision-1: the data section tiles exactly (ggml check) so trailing/gap bytes can be named; alignment base is the GGUF start.
6. **Head-4-KiB limitation** for probing and the big-endian version heuristic for identification.
7. **Sample and source list** (none existed in the repo).

## Inferences
| Claim | Evidence | Counter-evidence checked |
| --- | --- | --- |
| Sample stories260K starts with magic `GGUF`, version 3, tensor_count 48, kv_count 19 (u64 each) | E3: head 4 KiB decoded, layout matches gguf.md l.283-300 and ggml's header (`gguf.cpp:447-526`); first KV key is `tokenizer.ggml.tokens`, type 9 (array), element type 8 (string), count 512, 289 strings fit in the 4 KiB head with a plausible, ASCII-clean layout | Cannot say tensor_count 48 is "equal to entries found" (E3 candidate) without reading the whole table: not done by design |
| Tail of the sample is raw tensor data with no footer | E1: last 4 KiB is a run of plausible f32 values (`3f..` exponent bytes) | no checksum seen; one sample only |
| Spec text "multiple of 8" for alignment is superseded by "power of 2" in code | E5-ish (source code `gguf.cpp:618`) | both agree on default 32 |

## Open questions / next session
- Exact v1 field widths (spec does not state; need old llama.cpp `gguf.c`/`ggml.c` from 2023, or a v1 sample). Decide whether to support v1 at all (ggml dropped it).
- Verify on a real sample: `file_size == data_start + sum(pad(nbytes))`; that padding bytes are all zero; behavior when `general.alignment` != 32 (some writers); which writers produce non-tiling offsets.
- Big-endian: no sample; decide detection (version low-16-bits heuristic) and whether to byte-swap metadata only, tensors are raw bytes anyway.
- Confirm in `gguf-py` (`gguf/constants.py`, `gguf/quants.py`) the per-type block sizes (`GGML_QUANT_SIZES`) against `ggml-common.h`, and check whether older files with removed type ids 4,5,31-33,36-38 still appear in the wild.
- Check for a `general.generator`-style producer key and other provenance keys in real files (spec digest lists none).
- Hugging Face also serves GGUF metadata through a header endpoint; unverified and irrelevant to local parsing.
- Sibling formats not given tasks here: legacy GGML/GGMF/GGJT (`ggml`/`ggmf`/`ggjt` magics), llama2.c `.bin`, whisper.cpp `ggml-*.bin`, stable-diffusion.cpp (uses GGUF); mention only.
- Related: the `sentencepiece` and `transformers` FORMAT docs in this directory cover the tokenizer data that GGUF re-embeds in `tokenizer.ggml.*` (not checked).

## Test vectors
Not yet. Candidate: `stories260K.gguf` (v3, 1,185,376 bytes, 48 tensors, 19 KV, first KV `tokenizer.ggml.tokens` string[512]); expected coverage 100% with named padding once the table is parsed. Parser fix list above becomes the first Phase B test list.

Priority note: Phase A: status=identified schema=none netron=yes samples=public blockers=none family=Magic + KV metadata + tensor-info table + aligned data effort=M
