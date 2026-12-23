# FORMAT: imgdnn

Status: identified (magic only)   Updated: 2026-12-23
(no sample was read; pparse recognises the magic and keeps the file as one opaque region: `lazy/imgdnn`, view `Imgdnn`)
Blocked: no public layout; the vendor toolchain (Imagination Neural Compute SDK) is distributed through a developer portal (access terms not checked)
Producer(s): Imagination Technologies Neural Compute SDK (IMGDNN API, compiler for the PowerVR Series3NX/NNA neural network accelerator)        Extensions: `.dnn`, `params`, `.json` (Netron's registration; the `.json` and `params` entries look like they belong to a Paddle-Lite-style companion layout, unverified)        Backlog: TASK-100

Resolution: Netron **recognises** an IMGDNN file by its first six bytes, ASCII `IMGDNN`, and then refuses to
open it: "File contains undocumented IMGDNN data" (`imgdnn.js:15-17`). There is no reader behind it. This is the
whole of what is known from Netron. `ident/extensions.py` has a commented-out placeholder entry for it (l.327-338,
name "Unspecified", no links). The realistic first deliverable is identification only. Found missing by the
Netron gap list (TASK-81).

Priority note: Phase A: status=researched schema=none netron=yes(recognise only) samples=none blockers=vendor SDK, no public layout family=unknown (proprietary compiled artifact) effort=L

## Sources
| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| Netron `source/imgdnn.js` (46 lines) (local checkout 280e6cc7, accessed 2026-12-09) | RE (third-party reader) | magic `49 4D 47 44 4E 4E` ("IMGDNN") at offset 0, length >= 6 (`imgdnn.js:6-13`); `open()` always throws; an empty `Graph` class | MIT. Registered `['.dnn', 'params', '.json']` at `view.js:7325` (note the extension `'params'` has no dot) |
| https://developer.imaginationtech.com/solutions/neural-compute-sdk/ and https://developer.imaginationtech.com/ncsdk/ (web search results on 2026-12-09, summarised, **pages not fetched**) | official (vendor) | the Neural Compute SDK offers "compilation & runtime for neural networks" across CPU, GPU and NNA; IMGDNN is described as a neural network optimisation and runtime API | no file format information in the snippets |
| a university thesis PDF (docta.ucm.es, search result, snippet only) | folklore (secondary) | table of contents mentions "NNVM and the IMGIR format" and "IMGDNN runtime library" | IMGIR is the SDK's intermediate representation; no layout in the snippet |
| a search-result note: Imagination's IMGDNN API was integrated into Baidu's Paddle-Lite and PaddleSlim converts models for Imagination's NNA | folklore (secondary, search summary) | explains the extension list: Paddle Lite's NNA backend writes cache files whose names Netron guessed (`params`, `.json`) | not verified at the source |

Netron reader: recognise only.

## Versions
Unknown. No version field known.

## Samples
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| none local; none located | | | | | | |

A public sample was not found by one web search. Paddle-Lite's `imagination_nna` backend and the Imagination NC-SDK are the two producers to look at; both need the vendor compiler for the real artifact.

## Schema and family
- Schema: none.
- Netron reader: recognition only.
- Family (§4): none established. Magic at the start suggests a custom container; parser to copy once known: probably `lazy/om` (partitioned) but that is a guess (E0).

## Identification
- Magic / signature (source-stated, E5 for the six bytes, from Netron's check): `IMGDNN` at offset 0.
- Cheap structural checks: none known beyond the magic. A fixed header with a version, section table or sizes would be found by Phase B only with a sample.
- Distinguish from: SnapML, CNTK and TensorRT files that share the `.dnn` extension: the magic discriminates (none of those start with ASCII `IMGDNN`; SnapML is protobuf, so its first byte is a tag).
- Probe design: Rank.MAGIC on the 6 bytes alone (a signature of 6 printable ASCII characters at offset 0 is a strong but not structural claim). Report as "IMGDNN (undocumented)" and expose the file as one opaque region of known length; no parse.

## File map
One opaque region covering the whole file, named `imgdnn_data`, evidence E0 beyond the magic (bytes 0..6). Per the decision-1 convention it must not be called padding or zeros.

## Structures
Unknown.

## Tensors
Unknown. A compiled NNA binary typically holds quantized weights and a command stream for the accelerator (**general expectation, not a finding**).

## Graph
Unknown.

## Provenance metadata
Unknown.

## Companion files and dependencies
Possible `params` and `.json` companions (from Netron's extension list); not verified. No container parser needed so far.

## Schemas
None.

## Inferences
| Claim | Evidence | Counter-evidence checked |
| --- | --- | --- |
| A file starting with ASCII `IMGDNN` is an Imagination NNA compiled network. | E1: Netron's matcher and error text only. | no sample; no vendor statement read |

## Implementation (2026-12-23, yannt-1pb)
- `lazy/imgdnn`: probe Rank.MAGIC on `IMGDNN` at 0 (label "IMGDNN (undocumented)"); no extension rule (`.dnn` is
  shared). The parser checks the magic and steps over the file; the value keeps only `data_offset`.
- `view/imgdnn.py` (`Imgdnn`): `metadata()` (size), `regions()` = one opaque `imgdnn_data` region over the whole
  file (computed from the extraction size, so a resumed cut file is mapped right), `coverage()` = 0.
- Tests: `tests/unit/test_imgdnn_parser.py` (synthetic bytes), batch fixture `imgdnn` (load order, audit, XML resume).
- Worth keeping? It only stops `.dnn` files with this magic from being mislabelled; drop the commit if an
  identify-only parser is not wanted before a layout is known.
- 2026-12-23: one more web search found no public sample or layout.

## Open questions / next session
- Find any sample (Imagination developer portal downloads, Paddle-Lite demos for the Imagination NNA, forum posts) and run the first/last 4 KiB fingerprint check (§2).
- Read the Imagination Neural Compute SDK documentation (portal access may be gated: if so add a toolchain request on TASK-100 per the skill and stop).
- Read Paddle-Lite's `imagination_nna` backend source for how it names and writes the compiled model and its `params`/`.json` companions.
- Decide with the user whether an identify-only parser is worth registering before any layout is known (it would at least stop mislabelling `.dnn` files).

## Test vectors
None (no sample).
