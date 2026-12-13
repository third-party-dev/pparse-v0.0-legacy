# FORMAT: litertlm

Status: researched   Updated: 2026-12-09
(researched = from sources only, nothing confirmed on bytes; no sample was read)
Blocked: none
Producer(s): `litert-lm-builder`, `litert-lm pack` (Google AI Edge LiteRT-LM); `litert-lm-peek` inspects and unpacks        Extensions: `.litertlm`        Backlog: TASK-94

Resolution: LiteRT-LM is Google's **on-device LLM bundle**: a fixed 32-byte prefix, a FlatBuffers header
(`LiteRTLMMetaData`) that lists typed sections by byte range, and the sections themselves (TFLite models,
tokenizers, protobuf metadata, external TFLite weights, ...). It is a container whose children are other
formats pparse already tracks (TFLite TASK-77, SentencePiece TASK-60) plus protobuf. Named only as a sibling in
FORMAT-mediapipe.md and FORMAT-tflite.md before. Found missing by the Netron gap list (TASK-81).

Priority note: Phase A: status=researched schema=official netron=yes samples=none blockers=none family=partitioned container (+FlatBuffers header) effort=S

## Sources
| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| https://raw.githubusercontent.com/google-ai-edge/LiteRT-LM/main/schema/core/litertlm_header_schema.fbs (accessed 2026-12-09; 3895 bytes, sha256 365dc2116134...) | official | the whole header schema: primitive wrapper tables, `union VData`, `KeyValuePair`, `SystemMetadata`, `enum AnySectionDataType:ubyte`, `SectionObject`, `SectionMetadata`, `LiteRTLMMetaData` (`root_type`, l.172); section alignment rule in the comment above `SectionObject` | Apache-2.0 (Google AI Edge Authors, 2025). No `file_identifier` |
| https://raw.githubusercontent.com/google-ai-edge/LiteRT-LM/main/schema/core/litertlm_header.h (accessed 2026-12-09) | official | the **fixed prefix layout** (l.41-54), version constants `LITERTLM_MAJOR/MINOR/PATCH_VERSION = 1.9.0` (l.37-39), `kSectionSha256Key = "sha256"` (l.61), `CreateKeyValuePair` helpers | same repo, Apache-2.0 (GitHub API: Apache-2.0, last push 2026-12-09) |
| https://raw.githubusercontent.com/google-ai-edge/LiteRT-LM/main/docs/litert_lm_builder.md (accessed 2026-12-09) | official | builder/peek CLIs, default of moving TFLite weights into `TFLiteWeights` sections at the end of the file, `--weights-in-model-graph`, `uuid`/`creation_timestamp` system metadata, `SOURCE_DATE_EPOCH` | the tools double as an **oracle** (`litert-lm-peek --dump_files_dir`) |
| other files in the same repo `schema/core/`: `litertlm_read.cc`, `litertlm_print.cc`, `litertlm_section.h`, `litertlm_section_info.cc`, `litertlm_utils.cc` | official | reader and writer logic | listed from the repo tree, **not read** |
| Netron `source/litertlm.js` (143 lines), `source/litertlm-schema.js` (206), `source/litertlm-proto.js` (1131) (local checkout 280e6cc7, accessed 2026-12-09) | RE (third-party reader) | detection `LITERTLM` at 0 and length >= 32 (`litertlm.js:9-19`), version u32 x3 at 8/12/16, FlatBuffers read at offset 32, section dispatch (l.40-87: TFLiteModel -> tflite reader, SP_Tokenizer -> sentencepiece reader, LlmMetadataProto -> `LlmMetadata` protobuf) | MIT. Registered `['.litertlm']`, signature `/^LITERTLM/` at `view.js:7282`. Netron ignores the header end offset, the other section types and the section hashes |

Netron reader: yes.

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| SemVer in the prefix; current 1.9.0 | LiteRT-LM main (2026-12-09) | the schema comment: "pure section additions constitute a minor version bump", sections "cannot be re-ordered and or removed unless the major version is bumped" | none |

Section types known now (`AnySectionDataType`): 0 NONE, 1 GenericBinaryData, 2 Deprecated, 3 TFLiteModel, 4 SP_Tokenizer, 5 LlmMetadataProto, 6 HF_Tokenizer_Zlib, 7 TFLiteWeights, 8 EmbeddingMetadataProto, 9 ExecutorMetadataProto, 10 Text2SpeechMetadataProto, 11 Speech2TextMetadataProto, 12 Text2ImageMetadataProto, 13 Any2AnyMetadataProto. Which minor version added which is not mapped (the git history was not read).

## Samples
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| none local; none located | | | | | | |

Tiny sample recipe from the builder doc (not run): `litert-lm-builder system_metadata --str Authors "x" tflite_model --path schema/testdata/attention.tflite --model_type prefill_decode sp_tokenizer --path <sentencepiece.model> output --path demo.litertlm`; `SOURCE_DATE_EPOCH` plus an explicit `uuid` gives reproducible bytes. The repo's `schema/testdata/attention.tflite` is the test input named in the doc (size not checked). Public `.litertlm` model files exist (LiteRT-LM is a model-distribution format) but no URL was verified; they are large.

## Schema and family
- Schema: official `.fbs`, Apache-2.0, shippable under `data/fbs/litertlm/` (3895 bytes). Protobuf metadata messages (`LlmMetadata` etc.): Netron carries `litertlm-proto.js`; the upstream `.proto` path was not located in this pass.
- Netron reader: yes.
- Family (§4): partitioned proprietary container with a FlatBuffers header; closest parser to copy for the section table is `lazy/om` (partition table to unloaded children); the header itself is a `lazy/flatbuffers` schema-as-data parse.

## Identification
- Magic / signature (from source, E5-from-source): ASCII `LITERTLM` at offset 0.
- Cheap structural checks (<=4 KiB head): size >= 32; u32 major/minor/patch at 8/12/16 (major 1 so far); u64 `header_end` at 24 with 32 < header_end <= file size; the FlatBuffers root offset u32 at 32 lands inside [32, header_end).
- Distinguish from: nothing with the same magic; its child sections are TFLite (`TFL3` at 4 inside the section), SentencePiece (protobuf, no magic), zlib stream.
- Probe design: Rank.STRUCTURE (magic plus header_end check); version into `Match.reason` ("LiteRT-LM v1.9.0").

## File map
Source-stated layout (`litertlm_header.h` l.41-54 and the schema comments), unconfirmed on bytes:

| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0 | 8 | magic | ASCII `LITERTLM` | source | no |
| 8 | 12 | version | u32 major, u32 minor, u32 patch, little-endian | source | no |
| 20 | 4 | (unnamed in the source, called "Padding") | unknown | source says padding; fill value not confirmed | no |
| 24 | 8 | header_end | u64 LE: offset one past the last byte of the FlatBuffer metadata | source | no |
| 32 | header_end - 32 | metadata | FlatBuffers `LiteRTLMMetaData` | source | no |
| section[i].begin_offset | end - begin | section i | per `data_type` | source | no |
| between sections | - | gap | the source calls it padding: "Section i+1 begins no sooner than K * BLOCK_SIZE, K the smallest natural number with K * BLOCK_SIZE > Section[i].end_offset, BLOCK_SIZE = 16 * 1024" | source; fill byte unchecked, keep opaque until a sample shows it | no |

So section starts are 16 KiB-aligned after the header. Whether sections appear in offset order, whether they can overlap or leave unlisted space, and whether the last section ends at EOF are unknown (E4 tiling check to run on a sample).

## Structures
`LiteRTLMMetaData` (root): 0 system_metadata:SystemMetadata, 1 section_metadata:SectionMetadata.
`SystemMetadata`: entries:[KeyValuePair] (required). `KeyValuePair`: key:string, value:VData (union; tables wrapping UInt8 1, Int8 2, UInt16 3, Int16 4, UInt32 5, Int32 6, Float32 7, Bool 8, StringValue 9, UInt64 10, Int64 11, Double 12).
`SectionMetadata`: objects:[SectionObject] (required). `SectionObject`: 0 items:[KeyValuePair] (optional; holds `sha256` as a 64-char lowercase hex StringValue over exactly [begin_offset, end_offset), all zeros = no hash recorded), 1 begin_offset:u64, 2 end_offset:u64, 3 data_type:AnySectionDataType (ubyte). Extent: `end_offset - begin_offset` (a range, so it must be checked against `header_end`, file size and the alignment rule).

## Tensors
Not in this container. `TFLiteModel` sections are complete TFLite FlatBuffers (tensors via the TFLite parser, TASK-77). `TFLiteWeights` sections are external weights for a `TFLiteModel` section ("used together with TFLiteModel section to form a complete tflite.Model with weights"); by default the builder moves a model's large weights out of its FlatBuffer into such sections at the end of the file and deduplicates identical weight buffers (builder doc). How a TFLite tensor points into a `TFLiteWeights` section (buffer offset convention, which section pairs with which model) is **unknown**: Phase B question and the main reason tensor data cannot be listed from the TFLite child alone.

## Graph
Not in this container; each `TFLiteModel` child has its own graph (TASK-77).

## Provenance metadata
`system_metadata` key/value pairs (builder: `Authors`, `uuid`, `creation_timestamp`, user `--str` entries), the version triple, the `LlmMetadataProto` section (model/LLM parameters, tokenizer settings; Netron prints its non-default fields), per-section `items` (sha256 and others).

## Companion files and dependencies
- None as separate files. Child formats: TFLite (`lazy/flatbuffers` + `data/fbs/tflite`), SentencePiece `.model` (protobuf, TASK-60), `HF_Tokenizer_Zlib` (zlib-compressed Hugging Face tokenizer JSON: zlib codec exists; JSON parser exists), several `*MetadataProto` protobuf sections (need their `.proto` files), `TFLiteWeights` (raw weight bytes).
- Sections are **child extractions** over (begin_offset, end_offset) and go through the scanner, like archive members.
- No new `pparse-cont:` task needed.

## Schemas
Not shipped in this pass. Proposed: `data/fbs/litertlm/litertlm_header_schema.fbs` plus the rendered `schema.json`; protobuf messages from the upstream `.proto` files once located.

## Inferences
| Claim | Evidence | Counter-evidence checked |
| --- | --- | --- |
| The header is a 32-byte prefix followed by FlatBuffers, with `header_end` at byte 24. | E5-from-source: C++ constants in the official header; Netron opens the FlatBuffer at 32 (`litertlm.js:31`) and reads the version at 8/12/16 (l.27-29), which agrees. | Netron never reads `header_end` |
| Section data starts are 16 KiB aligned. | E5-from-source (schema comment); not seen on bytes. | none |

## Open questions / next session
- Get a real `.litertlm` (build one with `litert-lm-builder`, or a small public model) and confirm: prefix bytes, the padding bytes at 20, `header_end`, section tiling, gap fill value.
- Section order, overlap, and whether `header_end` and the first section's `begin_offset` are related.
- `TFLiteWeights` pairing and the tensor-to-weights reference.
- Locate the upstream `.proto` files for `LlmMetadata`, `EmbeddingMetadata`, `ExecutorMetadata`, `Text2*`/`Speech2Text`/`Any2Any` metadata and read `litertlm_read.cc` for validation rules (what a reader must reject).
- Which minor version added which section types.
- Do `.litertlm` files exist in an encrypted or compressed variant? Nothing seen in the sources read.

## Test vectors
None (no sample).
