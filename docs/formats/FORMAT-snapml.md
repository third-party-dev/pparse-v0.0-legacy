# FORMAT: snapml

Status: researched   Updated: 2026-12-09
(researched = from sources only, nothing confirmed on bytes; no sample was read)
Blocked: none known; no public specification and no upstream schema
Producer(s): Snap Lens Studio (SnapML): importing an ONNX or TFLite model produces a proprietary `.dnn` file inside a Lens project (per Snap's docs, via a search summary, see Sources)        Extensions: `.dnn`        Backlog: TASK-99

Resolution: "SnapML" is the on-device ML runtime in Snap's Lens Studio. Netron's `dnn.js` reads a `.dnn` file
as a **protobuf** message (`dnn.Model`) whose schema was **reverse-engineered by the Netron author** (field
names `a007`, `a008`, `a014` in the generated code mark fields of unknown meaning). Nothing official was
found. The `.dnn` extension is also registered by Netron for **CNTK** (`['.model', '.cntk', '.cmf', '.dnn']`,
TASK-28), **TensorRT** (list includes `.dnn`, TASK-62) and **IMGDNN** (TASK-100), so extension alone says
nothing. Found missing by the Netron gap list (TASK-81).

Priority note: Phase A: status=researched schema=unofficial netron=yes samples=none blockers=none family=protobuf (no schema in the vendor's hands) effort=M

## Sources
| Source | Kind (official / RE / folklore) | Covers | Notes |
| --- | --- | --- | --- |
| Netron `source/dnn.js` (247 lines), `source/dnn-proto.js` (353), `source/dnn-metadata.json` (local checkout 280e6cc7, accessed 2026-12-09) | RE (third-party reader) | detection (`dnn.js:8-14`): the protobuf tag scan must show field 4 with wire type 0 (varint) and field 10 with wire type 2 (length-delimited); decode as `dnn.Model` (l.16-30); graph construction (l.41-96) | MIT. Registered `['.dnn']` at `view.js:7317`; module marked `// Experimental`. The proto is a hand-built decoder (unknown fields `a007`, `a008`, `a014`), not a vendor `.proto` |
| https://developers.snap.com/lens-studio/lens-studio-workflow/advanced/source-control (found through a web search on 2026-12-09, summarised by the search tool, **page not fetched**) | official (vendor docs) | says a Lens Studio project may contain a proprietary `.dnn` file that represents an ML model file; no layout given | the "proprietary" wording is second-hand |
| https://developers.snap.com/lens-studio/features/snap-ml/ml-overview , ml-component docs (search results, not fetched) | official | Lens Studio imports ONNX, TFLite (older: TensorFlow frozen `.pb`) models; a 10 MB limit on SnapML assets in older docs | confirms the source formats, not the `.dnn` layout |
| https://www.github.com/ptrumpis/snap-lens-file-format (search result, **not read**) | folklore / RE (third party) | possibly describes the `.lens` bundle that carries assets such as `.dnn` | lead only |

Netron reader: yes.

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| `Model.version` int32 (field 2); Netron shows `SnapML v<version>` | Lens Studio versions not mapped | unknown | none |

## Samples
| File | sha256 | Size | Version | Source | License | Produced by (tool + command) |
| --- | --- | --- | --- | --- | --- | --- |
| none local; none located | | | | | | |

Candidate sources: Lens Studio projects and templates (the SnapML model zoo is linked from Snap's docs; the `.dnn` files may only exist inside the project's cache/Assets after an import; not checked), `.lens` bundles. Do not upload any sample anywhere (§1.9). Producing one needs Lens Studio (a desktop app; licence/login terms unchecked): record a toolchain request on TASK-99 if samples can't be found.

## Schema and family
- Schema: unofficial (Netron's decoder; see Structures). Shipping a reverse-engineered `.proto` we derive ourselves is allowed (facts, not code); Netron's file is a JS decoder and gives field numbers and wire types only.
- Netron reader: yes.
- Family (§4): protobuf without a vendor schema. Parser to copy: `lazy/protobuf` in schema-less mode with a handwritten descriptor (§8.4, "no schema available" path).

## Identification
- Magic / signature: none. A protobuf stream.
- Cheap structural checks (<=4 KiB head): the stream parses as protobuf tags to the end of the head window; Netron's discriminator: field 4 appears as a varint (the unpacked repeated `input_shape`) and field 10 as a length-delimited `Node`.
- Distinguish from: CNTK `.dnn`/`.model` (protobuf too, different schema), TensorRT `.dnn`, IMGDNN `.dnn` (starts with ASCII `IMGDNN`), any other protobuf file. The tag-set rule is weak: many protobuf files could satisfy it.
- Probe design: Rank.EXTENSION plus structure signals (STRUCTURE only if Phase B finds something stronger, such as a mandatory first field).

## File map
Source-stated: a single protobuf `dnn.Model`. Anything else (framing, trailer) is unknown.

## Structures
From Netron's decoder (`dnn-proto.js`; field number: name, type; **E1**, never confirmed on bytes):

| Message | Fields |
| --- | --- |
| `Model` | 1 name:string, 2 version:int32, 4 input_shape:[int32] (unpacked), 7 input_name:[string], 10 node:[Node], 12 input:[Parameter], 13 output:[Parameter], 14 a014:double (unknown) |
| `Parameter` | 1 name:string, 2 shape:Shape |
| `Shape` | 1-4 dim0..dim3: int32 |
| `Node` | 1 layer:Layer, 2 input:[string], 3 output:[string] |
| `Layer` | 1 name, 2 type:string, 3 filters:int32, 7 a007, 8 a008, ... plus `weight:[...]` (more fields in `dnn-proto.js` l.150-290, not copied) |
| `Buffer` | 5 data:bytes |
| `Tensor` | 1-4 dim0..dim3:int32, 5 data:bytes, 6 quantized_data:bytes |

Fixed 4-D shapes (`dim0..dim3`) suggest NCHW-style rank-4 tensors only.

## Tensors
- Weights: `Layer.weight` entries of `Tensor` (dims, float `data` bytes, optional `quantized_data` bytes). A quantization table appears in `dnn.js` (`Value` takes a `quantization` "lookup", l.115-120): a lookup-table quantization whose layout is unknown.
- dtype: Netron assumes float32 for inputs and outputs (`dnn.js:65,71`); weight data type per tensor not stated.
- Input shape quirk: with `input_name`/`input_shape` (4 ints per name) Netron reorders `[1], [3], [2], [0]` (`dnn.js:79,87`): the stored order is not the display order. Unexplained.

## Graph
`Model.node` list; edges by tensor **name** (`Node.input`/`output`); Netron renames duplicate output names to `name\n<node index>` (`dnn.js:47-55`), meaning names can repeat across nodes (a non-SSA graph). Layer `type` is a string (op type); attributes are the fixed `Layer` fields. Inputs/outputs from `Model.input`/`output` (or the legacy `input_name`/`input_shape`).

## Provenance metadata
`name`, `version`; nothing on producer. Unknown fields `a007`, `a008`, `a014`.

## Companion files and dependencies
None known. Protobuf parser exists. Possibly embedded in a `.lens` bundle (container not researched).

## Schemas
None to ship yet. Proposed after Phase B: a hand-written `data/proto/snapml/dnn.proto` with the proven fields named and the rest as `field_N`.

## Inferences
| Claim | Evidence | Counter-evidence checked |
| --- | --- | --- |
| `.dnn` from Lens Studio is a protobuf with the field layout above. | E1: Netron decodes it and wrote detection around tags 4 and 10; no sample read; the author has no vendor schema. | Snap calls the format proprietary (second-hand) |

## Open questions / next session
- Obtain any real `.dnn` (Lens Studio project or `.lens` file) and confirm the tag scan; decide which fields are E3+ (lengths tile, counts match).
- Read `ptrumpis/snap-lens-file-format` and Snap's source-control docs page for the context of where `.dnn` lives.
- Layer type catalogue (the `type` strings) and the unknown fields; the quantization lookup.
- Is `.dnn` ever encrypted or compressed by Lens Studio?
- Confirm that Snap has no public schema (search Snap's SDK / Lens Studio package for `.proto` or a `libSnapML` header).

## Test vectors
None (no sample).
