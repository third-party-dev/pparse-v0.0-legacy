# FORMAT: mlir

Status: researched   Updated: 2026-12-04
Blocked: none
Producer(s): MLIR-based compilers (LLVM `mlir-opt`/`mlir-translate`; IREE `iree-compile`; torch-mlir; StableHLO/XLA; TOSA reference tooling; TPU-MLIR `tpu-mlir`; many vendor backends)        Extensions: .mlir, .mlir.txt, .mlirbc, .txt        Backlog: TASK-46

## Resolution (read first)

`ident/extensions.py:430-441` lists one "mlir" entry covering four extensions,
but these are **two different kinds of artifact**, and the task description
("Intermediate representation for compiling and optimizing ML models") covers
both without distinguishing them:

1. **`.mlir` / `.mlir.txt` / (generic) `.txt`** are the **MLIR textual IR**, a
   human-readable **text language** (grammar + pretty-printer), analogous to
   LLVM `.ll` IR text. It is not a binary model-weight format: a `.mlir` file
   is source code for the MLIR parser, can contain tensor *types* (shapes,
   dtypes) but tensor *data* only as inline literal attributes (rare, mostly
   small constants) - there is no standard way for a `.mlir` text file to
   reference an external weights blob. Per the official LangRef, MLIR is
   "designed to be used in three different forms: a human-readable textual
   form suitable for debugging, ... and a compact serialized form suitable
   for storage and transport" - the textual form is explicitly one of three
   *representations of the same IR*, not itself a storage format (source
   below). This mirrors the project's existing resolution for `FORMAT-dot.md`
   (a text graph-description language, not a model format) - see that doc for
   the pattern. `.txt` as a bare extension is additionally ambiguous with
   every other plain-text format pparse identifies; it should only ever be a
   weak/extension-only signal.
2. **`.mlirbc`** is the **MLIR bytecode format**, a genuine **binary**
   container (magic bytes, version, typed length-prefixed sections) that is
   the "compact serialized form" LangRef refers to. This is the part of
   "mlir" that is a real binary file format worth a progressive pparse
   parser, and the rest of this doc is weighted toward it.
3. **StableHLO** is an MLIR dialect (a vocabulary of ops/types), not a
   separate serialization: "StableHLO uses the MLIR Bytecode Format for
   serialization" (StableHLO `docs/bytecode.md`, fetched 2026-12-04). A
   StableHLO model is therefore just a `.mlir` (text) or `.mlirbc` (binary)
   file whose top-level ops happen to be in the `stablehlo.*` dialect; Netron's
   own test corpus has a plain `.mlir` example named
   `dogs_vs_cats.stablehlo.mlir` (`test/models.json:3567-3568`). No separate
   StableHLO format/task is needed.
4. **TOSA** has *two* unrelated serializations that must not be confused:
   - as an MLIR dialect (`tosa.*` ops) inside `.mlir`/`.mlirbc`, same as any
     other dialect; **and**
   - a wholly separate, non-MLIR **FlatBuffers** container defined by ARM's
     `tosa/serialization_lib` (`tosa.fbs`, upstream at
     `git.mlplatform.org/tosa/serialization_lib`, mirrored on an Arm GitLab
     instance; found via web search 2026-12-04, not independently fetched -
     unconfirmed license, ARM/mlplatform.org projects are typically
     Apache-2.0). Netron has a dedicated reader for this
     (`source/tosa.js`/`tosa-schema.js`, FlatBuffers identifier `"TOSA"`,
     `tosa.js:6-9`) with its own `.tosa` extension and version-tagged samples
     (`conv_net_v0.80.tosa`, `conv_net_v1.0.tosa`, `squeezenet_v1.1.tosa`,
     `test/models.json:8977-8999`). This is a **distinct file format** from
     "mlir", not tracked anywhere in `ident/extensions.py`, and out of scope
     for TASK-46; flagged here only because the brief asked to resolve it
     (no new Backlog task created per this task's instructions - see Open
     questions).
5. **IREE** compiles MLIR (often via StableHLO/TOSA input dialects) down to
   its own runtime artifact, `.vmfb` - a FlatBuffers module with
   `file_identifier "IREE"`, `file_extension "vmfb"`, `root_type
   BytecodeModuleDef` (`iree-org/iree`
   `runtime/src/iree/schemas/bytecode_module_def.fbs`, fetched 2026-12-04,
   Apache-2.0 WITH LLVM-exception per its header). This is a **separate
   compiled container format**, not MLIR bytecode, and also out of scope here.

## Sources
| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| https://mlir.llvm.org/docs/BytecodeFormat/ (fetched 2026-12-04, via summary) | official | Magic number, PrefixVarInt encoding, top-level layout (magic, version varint, producer string, section list), named sections, dialect-versioning, section alignment/padding byte, compatibility promise | fetch returns a prose summary with quotes, not a byte-exact copy; no numeric section IDs stated on the page itself (those come from Netron's code, below) |
| https://mlir.llvm.org/docs/LangRef/ (fetched 2026-12-04, via summary) | official | States MLIR has three forms: textual (human-readable, debugging), in-memory, and "compact serialized form suitable for storage and transport" | confirms text vs. bytecode distinction used in Resolution |
| Netron `source/mlir.js` (local checkout dd82f5d, accessed 2026-12-04), 29469 lines | RE (third-party reader, cites LLVM source) | Full bytecode reader (`_.BytecodeReader`, line 7619+) re-implementing `llvm-project/mlir/lib/Bytecode/Reader/BytecodeReader.cpp` (cited at `mlir.js:7337`); text-form detection heuristics and a hand-written MLIR generic-syntax recursive-descent parser (`_.TopLevelOperationParser` etc.) | MIT license (Lutz Roeder, `LICENSE:1-3`). Not a schema in the flatbuffers/protobuf sense - it is a hand-written reader, but it independently confirms every byte-level claim below |
| Netron `source/mlir-metadata.json` (local checkout, accessed 2026-12-04), 142437 lines | RE (extracted descriptive metadata) | Large table of MLIR dialect op descriptors (name, summary, description, operands, regions, assembly format) across many upstream dialects (e.g. `acc.*`) | Not a wire-format schema; a documentation/op-registry dump, presumably generated from upstream TableGen `.td`/docs. Useful as an op-name reference, not for byte layout |
| Netron `source/tosa.js`, `source/tosa-schema.js`, `source/tosa-metadata.json` (local checkout, accessed 2026-12-04) | RE | TOSA's *separate* FlatBuffers serialization (see Resolution §4); FlatBuffers identifier check `reader.identifier === 'TOSA'` (`tosa.js:7-9`); `DType` enum (`tosa-schema.js:5-19`) | Confirms TOSA-the-binary-format is unrelated to MLIR bytecode |
| https://raw.githubusercontent.com/iree-org/iree/main/runtime/src/iree/schemas/bytecode_module_def.fbs (fetched 2026-12-04, via summary) | official | `file_identifier "IREE"`, `file_extension "vmfb"`, `root_type BytecodeModuleDef`, Apache-2.0 WITH LLVM-exception header | confirms `.vmfb` is IREE's own format, separate from MLIR bytecode (Resolution §5) |
| StableHLO `docs/bytecode.md` (raw, fetched 2026-12-04, via summary) | official | "StableHLO uses the MLIR Bytecode Format for serialization" | resolves StableHLO identity (Resolution §3) |
| https://raw.githubusercontent.com/llvm/llvm-project/main/LICENSE.TXT (fetched 2026-12-04) | official | "The LLVM Project is under the Apache License v2.0 with LLVM Exceptions" | license for LLVM/MLIR source and the format's reference implementation |
| `tests/labs/refonly/tflite/schemas/stablehlo.fbs` (local, PKG repo, read 2026-12-04) | official (TensorFlow Authors, Apache-2.0 header) | A *third*, experimental StableHLO-as-FlatBuffers prototype schema (`namespace stablehlo.flatbuf`), explicitly commented `"prototype for stablehlo schema, WIP"` / `"no runtime support is provided"` (file lines 15-17) | Surprising find: a third StableHLO serialization attempt exists but is explicitly experimental/unsupported upstream; not evidence of a shipped format, noted for completeness only |

Netron reader: yes, for both `.mlir`/`.mlir.txt`/`.txt` (text) and `.mlirbc`
(binary) - `source/mlir.js`, registered at `source/view.js:7334`
(`this.register('./mlir', ['.mlir', '.mlir.txt', '.mlirbc', '.txt']);`).

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| Bytecode v0-v6 (varint at file offset 4, `kVersion = 6` current max, `kMinSupportedVersion = 0`; Netron `mlir.js:7696-7699`) | LLVM/MLIR trunk, version bumped as features land | v1: dialect-versioning (`kDialectVersioning`, `mlir.js:7711`); v2: isolated regions as a lazy-loaded section (`mlir.js:7868`); v3: use-list ordering (`mlir.js:7950`, `8089`); v4: elided unknown block-arg location (`mlir.js:7743`, `7927`), op-count prefix in dialect section; v5: native properties encoding + extra `kProperties` section required (`mlir.js:7667`, `7732`); v6: current max, no decoding-path difference found in the lines read (unconfirmed - not traced further) | Netron test corpus has `.mlirbc` samples but their internal version was not opened/decoded in this pass |
| Text form: no file version/magic at all - unversioned grammar, forward-compatible only insofar as the grammar and dialect set are (LangRef, general statement, not version-numbered) | n/a | n/a | 43 `.mlir` samples in Netron's test set (`test/models.json`, grep count) |

## Samples
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| No local samples found in PKG | - | - | - | `find` over `tests/data` and `tests/labs` for `*.mlir*` returned nothing (only the unrelated `stablehlo.fbs` schema file under `tests/labs/refonly/tflite/schemas/`) | - | - |
| 43 `.mlir` text samples, e.g. `1043.mlir`, `Arith_canonicalize.mlir`, `ArmSME_roundtrip.mlir`, `cat_detector.mlir`, `dogs_vs_cats.stablehlo.mlir`, `embedding_bm1684x_f16_tpu.mlir` | not fetched | not fetched | mixed dialects/unknown | GitHub user-attachment zips, e.g. `https://github.com/user-attachments/files/23912306/Arith_canonicalize.mlir.zip` (`test/models.json:3475-3980`-ish range) | unknown | mix of compiler test dumps (`Arith_canonicalize`, `ctlz`, `codegen.toy`), TPU-MLIR (`embedding_bm1684x_f16_tpu.mlir`) and StableHLO exports (`dogs_vs_cats.stablehlo.mlir`) |
| 5 `.mlirbc` binary samples: `model.mlirbc`, `resnet50.mlirbc`, `sd-clip-tank.mlirbc`, `squeezenet.mlirbc`, `stable_diffusion_3_medium.mlirbc` | not fetched | not fetched | unknown | GitHub user-attachment zips (`test/models.json:3662-3744`) | unknown | likely IREE/StableHLO/torch-mlir pipeline dumps (unconfirmed - names only) |
| 3+ `.tosa` samples (separate FlatBuffers format, not MLIR - see Resolution §4): `conv_net_v0.80.tosa`, `conv_net_v1.0.tosa`, `squeezenet_v1.1.tosa` | not fetched | not fetched | TOSA spec v0.80 / v1.0 (per filename) | `test/models.json:8977-8999` | unknown | listed for completeness; not this format |
| Small-sample generation (not run, not downloaded; <=5 MB budget not spent) | n/a | n/a | n/a | `mlir-opt`/`mlir-translate --mlir-print-...` or `mlir-translate --serialize-bytecode` would emit tiny `.mlir`/`.mlirbc` files from a one-line `.mlir` input; needs the LLVM/MLIR toolchain, not installed in this pass | n/a | n/a |

No fingerprint check was performed (no sample downloaded in this breadth
pass, per the <=5 MB/no-mass-download rule); confidence in the binary magic
and section layout instead comes from agreement between the official LLVM
doc and Netron's independent re-implementation (see Identification).

## Schema and family
- Schema (binary, `.mlirbc`): none shippable as a `.proto`/`.fbs`-style
  schema - the container is a hand-rolled TLV/section format defined by prose
  + reference C++ code (`llvm-project/mlir/lib/Bytecode/`), not a
  machine-readable IDL. The *per-dialect attribute/type encoding* inside it
  is similarly code-defined (each dialect implements a
  `BytecodeDialectInterface`), so even a "complete" mlirbc parser needs a
  growing per-dialect table, much like Netron's 29k-line reader. Classify as
  unofficial/none for the shippable-schema sense in SKILL §2 item 4, even
  though the container framing itself (magic/version/sections) is official
  and simple enough to hand-write.
- Schema (text, `.mlir`): a formal grammar exists (LangRef + per-dialect
  "assembly format" declarations, partially captured in Netron's
  `mlir-metadata.json`), but it is a parser grammar, not a data schema -
  same situation as DOT (`FORMAT-dot.md`).
- Netron reader: yes, for both sub-forms (`source/mlir.js`).
- Family (§4 catalog):
  - `.mlirbc`: `none(magic + version + producer string + a linear list of
    typed, length-prefixed sections that must tile to EOF; closest existing
    pattern: lazy/om's self-describing partition/section table, though mlirbc
    sections are sequential TLV records, not an upfront offset table)`.
  - `.mlir`/`.mlir.txt`/`.txt`: `none(human-readable compiler IR text
    language; closest existing pattern: lazy/json / lazy/xml tokenizer-driven
    text parsing, same resolution as FORMAT-dot.md)`.

## Identification
- Magic / signature (`.mlirbc`): 4 bytes at offset 0, ASCII `M`, `L`, byte
  `0xEF`, ASCII `R` (`4D 4C EF 52`). Stated independently by the official doc
  ("four-byte magic number ... M, L, ï, R") and by Netron in two places
  (`mlir.js:19` `signature === 'ML\xEFR'` for sniffing, `mlir.js:7641` same
  check inside the real reader, citing `BytecodeReader.cpp` at `mlir.js:7337`)
  - **E5** (published spec + an independent implementation both decode it,
    and the two Netron call sites agree with each other).
- Cheap structural checks (<=4 KiB head) for `.mlirbc`: after the 4-byte
  magic, a PrefixVarInt version (0-6 observed range, `mlir.js:7696-7699`),
  then a NUL-terminated producer string (`mlir.js:7644`,
  `reader.parseNullTerminatedString()`), then a loop of
  `sectionIDAndHasAlignment` (low 7 bits = section ID 0-8, high bit = has
  alignment) + PrefixVarInt length [+ PrefixVarInt alignment + `0xCB` padding
  bytes to reach it, per the official doc] + that many bytes of section data;
  the loop must consume exactly to EOF and sections 0 (`kString`), 1
  (`kDialect`), 2 (`kAttrType`), 3 (`kAttrTypeOffset`), 4 (`kIR`) are always
  required, plus 8 (`kProperties`) when version >= 5 (`mlir.js:7641-7670`).
  This self-tiling loop is **E4** evidence for the section-table structure
  (own evidence, Netron's reader throws if it does not tile).
- Tail check: not documented by the spec and not inferable - MLIR bytecode
  is a sequential section stream with no documented trailer; whatever bytes
  are last belong to whichever section is written last (commonly the IR
  section or the resource/offset sections) - **no claim**, left for Phase B.
- Cheap structural checks for `.mlir` text: no magic. Netron's heuristic
  scans the first 64 KiB line-by-line for any of several regexes matching
  MLIR generic/pretty syntax (`module ...`, `tensor<...>`, `func.func @x`,
  `%x = "dialect.op"`, `%x = dialect.op`, type/attribute alias definitions
  `!x = !dialect.type<...>` / `#x = #dialect.attr<...>`, `loc(...)`, a
  dialect-qualified op before an `@symbol`, a trailing `: !type` or `->` type
  annotation) (`mlir.js:25-39`); if the extension is exactly `.mlir` and the
  whole scanned prefix was blank/comment lines, it is still accepted
  (`mlir.js:43-45`). This is a **content-sniffing heuristic**, not a format
  guarantee - E1/E2 only, same caveat as DOT's probe.
- Distinguish from: LLVM `.ll`/`.bc` (different magic: LLVM bitcode magic is
  `BC\xC0\xDE`, from general knowledge, **unconfirmed** - not fetched this
  pass) and from the `.tosa` FlatBuffers format (identifier `"TOSA"` at the
  FlatBuffers root-table offset, not at byte 0 the way mlirbc's magic is;
  `tosa.js:7-9`) - these must never be merged into one prober.
- Probe design: `Rank.MAGIC` for `.mlirbc` on the 4-byte signature;
  `Rank.STRUCTURE`-ish weak signal for `.mlir`/`.mlir.txt` via the regex
  bundle above, gated by extension; `.txt` alone should only ever be
  `Rank.EXTENSION` (lowest), since it collides with every generic text
  format pparse may see.

## File map
not covered in breadth pass. For `.mlirbc` a sketch is possible from sources
(all unconfirmed on a real sample - no sample opened this pass):
| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0 | 4 | magic | ASCII+byte `4D 4C EF 52` | E5 (see Identification) | no |
| 4 | varint | version | PrefixVarInt, 0-6 | E4 (self-consistent range check in reader) | no |
| after version | varint-terminated | producer | NUL-terminated string | E3 (official doc + Netron agree on field order) | no |
| remainder | repeated | sections 0,1,2,3,4,(5,6,7,8) | `id\|align_flag` byte + varint length [+ varint align + `0xCB` pad] + payload | E4 (loop must tile to EOF; required-section check) | no |

## Structures
not covered in breadth pass beyond the section-header shape above (no sample
opened). Each section's *internal* layout (string table entries, dialect
list entries, attr/type encodings via `DialectBytecodeReader`, the recursive
IR-section block/op/region tree, resource blobs) is traced in
`source/mlir.js` from line 7700 onward but was only skimmed for the section
IDs, not transcribed field-by-field in this pass - flagged for Phase B.

## Tensors
Textual MLIR: a `tensor<...>` *type* always carries shape+element type; a
literal tensor *value* (`dense<...>` attribute) can hold data inline as text,
but large weights are essentially never stored this way in practice - no
weights-file convention was found. Bytecode MLIR: dialects can attach binary
blobs via the resource mechanism (`kResource`/`kResourceOffset` sections,
`mlir.js` `_.ResourceSectionReader`) - this is the plausible path for
real tensor payloads inside `.mlirbc`, but the encoding was not traced this
pass (dtype mapping, alignment, offsets all open). Not covered further in
breadth pass.

## Graph
MLIR's "graph" is recursive, not flat: `module` -> (nested `module`s or)
`func.func` ops -> one or more `region`s -> one or more `block`s (basic
blocks, SSA) -> a linear list of `operation`s, each of which may itself carry
further nested regions (e.g. control-flow or structured ops). Netron's model
builder walks exactly this shape to produce `functions`/`modules`/metadata
(`mlir.js` `mlir.Model` constructor, ~line 132-250): it detects `*.func`
(incl. versioned `*.func_vN`) and `*.module` ops by name suffix, builds a
symbol table per level, and represents nested modules as path-qualified
names. This is a genuine control-flow graph with subgraphs (regions) and
blocks, not a DAG of named tensors - noted for decision-3 friction below.

## Provenance metadata
The only mandated provenance field is the bytecode producer string (NUL-
terminated, right after the version varint, `mlir.js:7643-7644`,
`this.producer = reader.parseNullTerminatedString();`) - free-form, set by
whatever tool wrote the file (e.g. `"MLIR..."`, observed informally in
Netron's UI code building `` `MLIR Bytecode v${reader.version.value}` ``
alongside it, `mlir.js:120-121` - E3, directly read from the reader's own
output variable). Text MLIR has no mandated provenance field; tools
sometimes emit a leading `// RUN:` / comment banner (seen in Netron's
split-file detection for `-mlir-print-ir-after-all` dumps,
`mlir.js:63-66`), but that is a convention, not a format rule.

## Companion files and dependencies
None identified for either sub-form at this pass. No external-weights
convention was found for `.mlir`/`.mlirbc` (unlike ONNX `external_data` or
safetensors index shards) - open question for Phase B (is a resource section
ever used to point at an external file, as opposed to embedding the blob?).

## Schemas
None to ship (see Schema and family above - the container framing could be
hand-described as a tiny internal layout table if a progressive parser is
written, but there is no upstream IDL file to vendor).

## Inferences
- Binary magic `4D 4C EF 52` at offset 0 identifies `.mlirbc` - **E5**
  (official spec text + independent Netron implementation agree, and Netron
  checks it at two independent call sites that must stay consistent with
  each other for the reader to function).
- The section-ID loop (0-8, required set depends on version, must tile
  exactly to EOF) describes the top-level bytecode structure - **E4** (self-
  consistent: Netron's reader throws on missing required sections or
  trailing garbage; this is the reader's own internal check, not yet cross-
  checked against a real file in this pass).
- `.mlir`/`.mlir.txt`/`.txt` are a text IR *language*, not a binary model
  format - **E3** (two independent official-doc statements: LangRef's
  "three forms" framing, and the bytecode doc's framing of bytecode as "the
  compact serialized form" implies text is not that form; no binary magic
  exists for `.mlir` per Netron's content-only sniffing).
- StableHLO is not a separate format - **E3** (official StableHLO doc states
  it reuses MLIR's bytecode format for serialization; a plain-text StableHLO
  `.mlir` sample exists in Netron's own test corpus).
- TOSA-the-FlatBuffers-container and IREE's `.vmfb` are both distinct,
  non-MLIR formats - **E3** for TOSA (Netron's independent reader keys on a
  different, FlatBuffers-root identifier `"TOSA"`, unrelated to the mlirbc
  magic) and **E4** for `.vmfb` (official upstream `.fbs` schema file states
  its own `file_identifier`/`file_extension`/`root_type`, directly fetched).

## Open questions / next session
- No sample was opened this pass (breadth-pass budget). Next session should
  download one tiny `.mlirbc` (e.g. via `mlir-translate
  --serialize-bytecode` on a one-line `.mlir`, or one of Netron's small test
  zips after checking its size) and do the <=4 KiB head/tail fingerprint
  check to move Status to `identified`, then trace the `kString`/`kDialect`
  section bodies.
- Resource-section mechanics (how tensor-like blobs attach to ops, their
  dtype/shape encoding if any, whether external files are ever referenced)
  are untraced - this decides whether `.mlirbc` ever reaches the "Tensors"
  tier at all versus staying permanently metadata/graph-only.
- Per-dialect attribute/type bytecode encodings are effectively unbounded
  (every dialect can define its own); a pparse parser will need to decide
  how much dialect coverage to attempt vs. leaving unknown dialects as
  opaque per-op blobs (ties into decision-1).
- Whether `.txt` (bare) ever actually appears as an MLIR file in the wild
  (vs. just being Netron's generic fallback registration) is unconfirmed;
  recommend treating `.txt` as extension-only, lowest-rank signal.
- TOSA's own FlatBuffers container and IREE's `.vmfb` are real, separate AI
  file formats with no Backlog task found (`backlog search "tosa"`/
  `"iree"`/`"stablehlo"` on 2026-12-04 found no dedicated task - see note
  below); not created here since this task's scope is `.mlir`/`.mlirbc`
  identity resolution, not new format intake.
- LLVM bitcode magic (`BC\xC0\xDE`) as the thing `.mlirbc` must be
  distinguished from is stated from general knowledge only - **unconfirmed**,
  not fetched from an LLVM source this pass.

## Test vectors
not covered in breadth pass (no sample opened).

Priority note: Phase A: status=researched schema=none netron=yes samples=public blockers=none family=none(TLV-sectioned IR bytecode; text form is a language, not a model format) effort=M
Two sub-artifacts share one ident entry: `.mlirbc` is a real binary container
(official magic+varint+section framing, Netron independently re-implements
it in full) worth a progressive parser; `.mlir`/`.mlir.txt`/`.txt` are MLIR's
text IR language, not a binary model format (same resolution as DOT) and
should stay low priority / metadata-only. Phase B should fetch one tiny
`.mlirbc` sample first and fingerprint the section loop before anything else.
