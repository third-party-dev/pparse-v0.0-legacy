# FORMAT: sentencepiece

Status: identified   Updated: 2026-12-04
(identified = structure confirmed on the first 4 KiB of one public sample and the last 4 KiB (tail); the rest comes from sources only)
Blocked: none (protobuf wire parser exists in `lazy/protobuf`; the `ModelProto` schema is small, official and Apache-2.0)
Producer(s): SentencePiece (Google, `google/sentencepiece`): `spm_train` / `SentencePieceTrainer.train()` (writes `.model` + `.vocab`), `spm_export_vocab` (re-creates `.vocab` / `.syms` from a `.model`), `spm_to_fb` (`.model` -> `.spm.fb`); third-party converters also write `.model` (see Open questions)        Extensions: .model (protobuf), .vocab (text), .spm.fb (FlatBuffers, "Lite")        Backlog: TASK-60

Resolution: the task text ("SentencePiece files (.model)") and `ident/extensions.py:697-709`
(`exts: ['.model']`, note "Serialization format: .model / .vocab binary files.") are
partly wrong. From sources:

| Artifact | What it is | Distinct format? |
| --- | --- | --- |
| `<prefix>.model` | The serialized protobuf message `sentencepiece.ModelProto` (whole file = one message, nothing else): `pieces` (the vocabulary, id = position), `trainer_spec`, `normalizer_spec`, optional `denormalizer_spec`. Written by `output->Write(model_proto.SerializeAsString())` (`trainer_interface.cc:765`), read by `ParseFromArray` of the whole file (`sentencepiece_processor.cc:1505-1523`). | Yes (protobuf, proto2, no magic) |
| `<prefix>.vocab` | **Not binary and not read back by the library for tokenizing.** A UTF-8 text companion, one line per piece in id order: `piece<TAB>score` (default) or just `piece` when `vocabulary_output_piece_score=false` (`trainer_interface.cc:784-792`). It is a lossy export of `ModelProto.pieces` (no piece type, no specs). `spm_export_vocab` can regenerate it, or the `syms` form `piece<TAB>index` (`spm_export_vocab_main.cc:42-53`). The extension note in `ident/extensions.py` ("binary files") is wrong for `.vocab`. | Text; derived, no information beyond `.model` |
| `<name>.spm.fb` | A FlatBuffers re-encoding of the same model for the "SentencePiece Lite" runtime (`lite/`), made by `spm_to_fb` / `sentencepiece.convert_to_flatbuffer`; endian-dependent (`lite/README.md:165`). Not in `ident/extensions.py`. | Yes, distinct (FlatBuffers), new in recent upstream (pip 0.2.3 era); schema `lite/sentencepiece_lite.fbs` read only through a summary (see Schema and family) |

The `.model` extension is shared with many unrelated formats in `ident/extensions.py`
(lines 54, 134, 163, 353, 379, 392, 550, 590, 631, 643: bigdl, cntk, darknet, keras,
sklearn-like pickles, megengine, onnx, ...), so extension alone is a very weak signal.
Relation to Hugging Face `tokenizer.json` is out of scope.

## Sources
| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| https://raw.githubusercontent.com/google/sentencepiece/master/src/sentencepiece_model.proto (accessed 2026-12-04) | official | the whole `.model` schema: `TrainerSpec` (l.24-231), `NormalizerSpec` (l.234-263), `ModelProto` (l.269-307) with nested `SentencePiece` (l.270-288) and `Type` enum (l.271-280) | proto2, `package sentencepiece`, `optimize_for = LITE_RUNTIME` (l.15-20); Apache-2.0 header (l.1-13), repo LICENSE Apache-2.0. Line numbers from local copy |
| https://raw.githubusercontent.com/google/sentencepiece/master/src/trainer_interface.cc (accessed 2026-12-04) | official | how files are written: `SaveModel` (l.757-766: `SerializeAsString`), `SaveVocab` (l.768-796), `Save` writes `<model_prefix>.model` and `.vocab` (l.798-806); piece order in `Serialize`: meta pieces (unk/bos/eos/pad/control/user-defined/bytes) placed at their reserved ids with score 0.0, then trained pieces (l.712-731), then `trainer_spec`, `normalizer_spec`, `denormalizer_spec` only if it has a TSV rule (l.733-738) | Apache-2.0 |
| https://raw.githubusercontent.com/google/sentencepiece/master/src/sentencepiece_processor.cc (accessed 2026-12-04) | official | loader: `Load(filename)` -> `io::LoadModelProto` (l.90-94, 1505-1523: read all, `ParseFromArray`), `LoadFromSerializedProto` (l.106-111) | no header, magic, version or checksum is read or checked |
| https://raw.githubusercontent.com/google/sentencepiece/master/src/model_interface.cc (accessed 2026-12-04) | official | validation of pieces: piece size < 8000 bytes (l.98-99), non-empty (l.119), no embedded NUL except an UNUSED `\0` piece (l.121-128 and following), byte pieces named `<0x%02X>` (`ByteToPiece`, l.272-281), whitespace meta symbol U+2581 (UTF-8 `E2 96 81`, l.89) | Apache-2.0 |
| https://raw.githubusercontent.com/google/sentencepiece/master/src/model_factory.cc (accessed 2026-12-04) | official | `trainer_spec.model_type` selects the algorithm: UNIGRAM, BPE, WORD, CHAR (l.33-40) | |
| https://raw.githubusercontent.com/google/sentencepiece/master/src/normalizer.cc (accessed 2026-12-04) | official | `NormalizerSpec.precompiled_charsmap` blob layout: `u32` trie size (native-endian, byte-swapped on big-endian hosts, l.294-304), trie size must be >= 1024 and a multiple of 1024 (l.311-313) and < blob size minus 4 (l.306), then the trie bytes, then the normalized-string pool which must end in `\0` (l.326-334) | double-array trie (Darts) per `Darts::DoubleArray` use (l.66-84); internal layout beyond that unread |
| https://raw.githubusercontent.com/google/sentencepiece/master/src/spm_export_vocab_main.cc (accessed 2026-12-04) | official | `.vocab` / `.syms` export | |
| https://raw.githubusercontent.com/google/sentencepiece/master/README.md and `lite/README.md` (accessed 2026-12-04) | official | `.model` is "self-contained" (normalization rules, vocabulary, segmentation model; README l.99); Lite runtime executes on `.spm.fb` (lite/README l.5), `spm_to_fb` / `convert_to_flatbuffer` (l.167-188) | `.spm.fb` is a newer artifact; fbs file `lite/sentencepiece_lite.fbs` listed in the repo tree but not read |
| https://github.com/google/sentencepiece/blob/master/doc/normalization.md (accessed 2026-12-04) | official | built-in rule names `nmt_nfkc` (default), `nfkc`, `nmt_nfkc_cf`, `nfkc_cf`, `identity`; custom TSV rules get compiled into the `.model` | default name constant `kDefaultNormalizerName = "nmt_nfkc"`, `sentencepiece_trainer.cc:40` |
| https://pypi.org/pypi/sentencepiece/json (accessed 2026-12-04) | official | PyPI `sentencepiece` 0.2.3, license_expression `Apache-2.0` | |
| Netron `source/sentencepiece.js`, `source/sentencepiece-proto.js`, `source/view.js:7335,7587` (local checkout dd82f5d, accessed 2026-12-04) | RE (third-party reader) | see below | Netron MIT (Lutz Roeder) |

Netron reader: **yes** (`source/sentencepiece.js`, bundled generated decoder `source/sentencepiece-proto.js`, 572 lines). `match` (`sentencepiece.js:6-19`) accepts a file whose top-level protobuf tags are 3 to 5 distinct field numbers all <= 5 and all wire type 2 (length-delimited), with fields 1, 2, 3 present as wire type 2, and in the merged nested view: `pieces[1]` has fields 1 = bytes, 2 = fixed32, 3 = varint; `trainer_spec[2]` has field 4 (`vocab_size`) as varint. A second, looser registry entry for the same message is in `view.js:7587` (field numbers/wire types of `TrainerSpec` fields 1,2,3,4,5,6,7,10,16,40-43 and top-level 3,4,5). `open` decodes `ModelProto` (`sentencepiece.js:21-33`) and shows every top-level field as a "node" (`sentencepiece.js:44-86`); there are no tensors and no real graph. The generated decoder covers all `TrainerSpec` fields (l.4-368), `NormalizerSpec` (l.375-447), `ModelProto` fields 1,2,3,5 (l.449-471) and `SentencePiece` fields 1-3 (l.512-535).

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| No version field anywhere: no header, magic or version in the file (`sentencepiece_processor.cc:1505-1523`) | PyPI `sentencepiece` 0.2.3 is current (2026-12-04). Writer changes can only be inferred from fields present | proto2 field set only grows; `TrainerSpec` has deprecated fields 5, 6, 12, 13, 49-52 (`sentencepiece_model.proto:215-226`), `ModelProto` field 4 reserved (old `self_test_data`, l.302), `pretokenization_delimiter=53`, `seed_sentencepieces_file=54`, `auto_character_coverage=55` are the newest (l.140, 207, 210; "Next id: 55" l.23). The unknown-field range `200 to max` is reserved for extensions in all four messages | `kyoto_ja_unigram_8000.model` (older writer, see Inferences) |

## Samples
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| none local in the pparse tree (`find tests -iname "*.model" -o -iname "*.vocab" -o -iname "*.spm"` empty) | | | | | | |
| `kyoto_ja_unigram_8000.model` (scratchpad copy only: /tmp/claude-1000/s/807194241304/scratchpad/spm/kyoto.model) | e39551e7ab937745b25edf55a7399d3c78948fda1dabca6b1781df2fcec67f65 | 352301 | older writer (control pieces have no `score` field) | https://raw.githubusercontent.com/google/sentencepiece/master/python/test/kyoto_ja_unigram_8000.model (a test fixture in `python/test/`) | repo Apache-2.0; licence of the training corpus unconfirmed | unknown; unigram, vocab 8000 by file name (unconfirmed) |
| any small model | | | | | | `python -c "import sentencepiece as spm; spm.SentencePieceTrainer.train(input='x.txt', model_prefix='m', vocab_size=...)"` writes `m.model` + `m.vocab` (README l.42-46 shows `train(..., vocab_size=1000)` and `model_file=`); not run |
| large public models (not downloaded) | | | | | | T5 `spiece.model` (32k unigram), Gemma 3 (256k BPE) are named in README l.111-118 as examples |

## Schema and family
- Schema: **official**, `.proto` (proto2), Apache-2.0, **shippable** as package data (`src/thirdparty/pparse/data/`) or hand-coded: only about 60 numbered fields in total; `pieces` alone covers the vocabulary.
- Netron reader: yes (`source/sentencepiece.js`, `source/sentencepiece-proto.js`).
- Family (§4 catalog): "Protobuf graph (+ weights inside or beside)" fits only partially: it is a **protobuf non-model artifact** (SKILL §4 "Non-model artifacts": "protobuf (sentencepiece `.model`)"): there is no tensor and no graph tier. Closest parser to copy: `lazy/protobuf` (ONNX). Phase A line uses `none(protobuf tokenizer artifact, no tensors/graph)`.
- `.spm.fb`: FlatBuffers family (`lazy/flatbuffers`), schema https://raw.githubusercontent.com/google/sentencepiece/master/lite/sentencepiece_lite.fbs (accessed 2026-12-04, via a summarising fetch, so unconfirmed): `namespace sentencepiece.lite`, `root_type ModelProto`, **no `file_identifier`** reported (so no magic at offset 4); tables `NormalizerSpec` and `ModelProto` with columnar `pieces:[string]`, `scores:[float]`, `types:[PieceType]`, id fields and prebuilt trie blobs (`pieces_trie_blob`, `prefix_matcher_trie_blob`, `char_bigram_trie_blob`, `force_align: 8`). Re-fetch raw and quote line numbers in Phase B.

## Identification
- Magic / signature: **none** for `.model`. First byte is almost always `0x0A` (field 1 `pieces`, wire type 2): confirmed on the sample, whose first 12 bytes are `0a 09 0a 05 3c 75 6e 6b 3e 18 02 ...` = `pieces[0] = {piece="<unk>", type=UNKNOWN(2)}` (E5 on the sample, head 4 KiB).
- Cheap structural checks (<=4 KiB head): top-level stream is a sequence of `0x0A <varint len> <SentencePiece>` records (all of the first 320 pieces parse in the head with tags 1 (bytes), 2 (fixed32 float), 3 (varint), and the walk ends cleanly at a record boundary after 4093 bytes); first pieces are normally `<unk>`(2), `<s>`(3), `</s>`(3) (the `trainer_spec` defaults `unk_id=0,bos_id=1,eos_id=2`, `sentencepiece_model.proto:191-193`; unk may be absent when `unk_id=-1` with byte fallback, l.188-190). Netron's weaker test is in the Netron paragraph above.
- Tail check: the sample ends with `... 00 18 01 20 01`: the end of a NUL-terminated normalized string pool (`normalizer.cc:332`) followed by `NormalizerSpec` fields 3 (`add_dummy_prefix=1`) and 4 (`remove_extra_whitespaces=1`) (`sentencepiece_model.proto:245,248`); `normalizer_spec` is therefore the last top-level field of this file, as the writer order implies (`trainer_interface.cc:733-738`). Field 5 (`escape_whitespaces`, default true) is absent in this older sample: a writer difference, not an error.
- Distinguish from: other protobufs with no magic (ONNX `ModelProto` starts `08 <ir_version>`, so field 1 varint, not 0x0A length-delimited; TF/Caffe/other protobufs: need field-number sets), and everything else sharing `.model`. Discriminating test: top-level field 1 is length-delimited and each record is a sub-message whose first field is a UTF-8 string, followed by a float; field 2 `trainer_spec` with `vocab_size` (field 4) varint.
- Probe design: Rank.STRUCTURE (not MAGIC). Weak signals: ext `.model`; first byte 0x0A; the tag set above; piece strings valid UTF-8; `len(pieces) == trainer_spec.vocab_size` when `hard_vocab_limit` (`trainer_interface.cc:742-751`, source-stated, unconfirmed on bytes). `.vocab`: no magic, text lines with a TAB and a float; claim only alongside a `.model` of the same stem. `.spm.fb`: FlatBuffers identifier unknown (not read).

## File map
Not covered in breadth pass beyond: the whole `.model` is one `ModelProto` message with no header or trailer; top-level order written by the trainer is `pieces*` (field 1), `trainer_spec` (2), `normalizer_spec` (3), optional `denormalizer_spec` (5) (`trainer_interface.cc:712-738`; source-stated, tail of the sample consistent). Sample offsets beyond the first and last 4 KiB were not read.

## Structures
Source-stated field tables (unconfirmed on bytes except where marked); from `sentencepiece_model.proto`:

| Message / field | Number | Type | Notes |
| --- | --- | --- | --- |
| `ModelProto.pieces` | 1 | repeated `SentencePiece` | id = index in the list; confirmed (E5 on 320 pieces in the head) |
| `ModelProto.trainer_spec` | 2 | `TrainerSpec` | the training options, incl. `model_type`=3 (enum UNIGRAM=1, BPE=2, WORD=3, CHAR=4, l.48-54), `vocab_size`=4, `unk_id`=40, `bos_id`=41, `eos_id`=42, `pad_id`=43, `byte_fallback`=35 |
| `ModelProto.normalizer_spec` | 3 | `NormalizerSpec` | `name`=1, `precompiled_charsmap`=2 (bytes), `add_dummy_prefix`=3, `remove_extra_whitespaces`=4, `escape_whitespaces`=5, `normalization_rule_tsv`=6 |
| `ModelProto.denormalizer_spec` | 5 | `NormalizerSpec` | only if a denormalization TSV was given |
| field 4 | 4 | reserved | old `self_test_data` |
| `SentencePiece.piece` | 1 | string | non-empty, < 8000 bytes |
| `SentencePiece.score` | 2 | float (fixed32, little-endian per protobuf) | unigram log-prob, BPE merge priority-like; meta pieces are 0.0 |
| `SentencePiece.type` | 3 | enum, default NORMAL | NORMAL=1, UNKNOWN=2, CONTROL=3, USER_DEFINED=4, UNUSED=5, BYTE=6 (l.271-280; numeric order is not alphabetical: BYTE=6, UNUSED=5) |

`precompiled_charsmap` inner layout (source-stated `normalizer.cc:294-334`): `u32 trie_size` (native/little-endian), `trie_size` bytes of double-array trie (units of 4 bytes, size multiple of 1024), then a NUL-terminated string pool; trie values are offsets into the pool. Opaque for a first parser (named region).

## Tensors
Not covered in breadth pass. There are no tensors: the model has no weights beyond per-piece scores (floats) and the charsmap blob; Phase B should expose these as metadata/an opaque region rather than as tensors (decision-2 note below).

## Graph
Not covered in breadth pass. No graph: the segmentation algorithm is chosen by `trainer_spec.model_type` (`model_factory.cc:33-40`).

## Provenance metadata
`trainer_spec` records the training parameters (input paths in `input`=1, `model_prefix`=2, `vocab_size`, coverage etc.): this is the only provenance (no producer/version string, no timestamp in the proto). `input` may leak local file paths (privacy note: `doc/options.md#4-tokenization--vocabulary-constraints` is linked by the README for publishing considerations; unread).

## Companion files and dependencies
- `<prefix>.vocab` (text, derived; same stem as the `.model`; found by name only; never required). Scanner `Claim` candidate: `.model` + `.vocab` pair, or a lone `.vocab` (weak).
- `.spm.fb` is a separate artifact produced from a `.model`.
- No container without a pparse parser is needed (plain protobuf binary; `lazy/protobuf` exists). No `pparse-cont:` task created.

## Schemas
Shippable: `sentencepiece_model.proto` (Apache-2.0), upstream master as of 2026-12-04. Not yet copied into `data/`. (Phase B/E: either descriptor set or hand-coded decoder.)

## Inferences
| Claim | Evidence | Counter-evidence checked |
| --- | --- | --- |
| `kyoto_ja_unigram_8000.model` is a `sentencepiece.ModelProto` | E5 on head: 320 consecutive `0x0A`-framed `SentencePiece` records parse with the published field numbers/wire types (tags 1/2/3 only); first three are `<unk>` UNKNOWN, `<s>` CONTROL, `</s>` CONTROL | only the head and tail 4 KiB read; `trainer_spec` (field 2) not located, so `model_type`/`vocab_size` unchecked |
| Tail is end of `precompiled_charsmap` pool + `NormalizerSpec{add_dummy_prefix, remove_extra_whitespaces}` | E3: final byte before `18 01 20 01` is `00` (pool must be NUL-terminated, `normalizer.cc:332`); `18 01`/`20 01` match fields 3/4 of `NormalizerSpec` | the length prefix of the charsmap is outside the tail window |
| This sample comes from an older writer than current master | E1: control pieces lack `score` (master writes `set_score(0.0)`, `trainer_interface.cc:715-720`), and `escape_whitespaces` is absent from the tail | could also be a third-party tool; the file name only |

## Open questions / next session
- Locate `trainer_spec` / `normalizer_spec` offsets in the sample (needs a walk over the whole file: Phase B) and check `len(pieces) == vocab_size`.
- Quote `lite/sentencepiece_lite.fbs` line numbers and obtain a sample `.spm.fb` for the `.spm.fb` identification (the fbs reports no file identifier: confirm on a real `.spm.fb`, none found public in this pass); decide whether it is a second FORMAT doc or part of this one.
- Third-party writers: do converters (e.g. Hugging Face `tokenizers`/`transformers` slow-to-fast conversion, which patch `ModelProto` in Python) produce files that differ (extra pieces, `UNUSED`, NUL piece workaround noted at `sentencepiece_processor.cc:~115-125`, issue 1308)? Not researched.
- Unknown-field handling: proto2 `extensions 200 to max` in all messages: a parser must keep unknown fields as opaque regions.
- Names of public tiny samples with clear licenses; the corpus licence of `kyoto_ja_unigram_8000.model`.
- Sibling formats without tasks: SentencePiece Lite `.spm.fb`; Hugging Face `tokenizer.json` (out of scope).
- Decision notes. decision-1 (opaque regions/coverage): `precompiled_charsmap` (trie + pool) is a sizeable opaque blob; unknown extension fields possible. decision-2 (dtype registry): only F32 piece scores (fixed32); no tensor dtypes. decision-3 (Graph view): none (no graph; `model_type` selects an algorithm).

Priority note: Phase A: status=identified schema=official netron=yes samples=public blockers=none family=none(protobuf tokenizer artifact, no tensors/graph) effort=S

## Test vectors
Not covered in breadth pass. Sample `kyoto_ja_unigram_8000.model` (352301 bytes, sha256 above): head record 0 = `<unk>` type 2; records 0-2 = `<unk>`,`<s>`,`</s>`; 320 whole pieces in the first 4096 bytes (walk ends at offset 4093); last 4 bytes `18 01 20 01`.
