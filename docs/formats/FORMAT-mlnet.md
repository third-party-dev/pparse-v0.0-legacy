# FORMAT: ML.NET

Status: archive, component headers, schema, tensors, and pipeline graph
Updated: 2026-12-15
Producers: ML.NET `MLContext.Model.Save`, older model repositories, Model Builder
Extensions: `.zip`, `.mlnet`, `.idv` and repository member `Model.key`
Beads: `yannt-gyz`

ML.NET saves a ZIP repository of independently versioned component streams.
Each component has a `Model.key` and may have child components, a training
schema, or named side streams. Windows-written archives use literal
backslashes in ZIP member names. The parser retains the original names and
uses slash-separated paths for component lookup. TensorFlow and ONNX data can
appear inside length-prefixed side streams.

## Sources and versions

| Source | Authority and license | Layout evidence | Accessed |
| --- | --- | --- | --- |
| [Microsoft ML.NET e33e0ef](https://github.com/dotnet/machinelearning/tree/e33e0efa061695b15a7380a964040ed74efebb4d) | Official, MIT | `ModelHeader.cs`, repository entry names, BinaryWriter fields, `TransformerChain.cs`, concatenation and prediction ports, linear and FastTree record readers and writers | 2026-12-15 |
| [IDV specification](https://github.com/dotnet/machinelearning/blob/e33e0efa061695b15a7380a964040ed74efebb4d/docs/code/IdvFileFormat.md) | Official, MIT | DataView header, column TOC, codec descriptors, metadata and data-block indexes | 2026-12-15 |
| [Netron ML.NET reader](https://github.com/lutzroeder/netron/blob/main/source/mlnet.js) | Independent reader, MIT | Component catalog, repository paths, IDV codecs and recorded layouts | 2026-12-15 |
| [Microsoft ML.NET samples](https://github.com/dotnet/machinelearning-samples) | Public repository | Iris, SDCA, FastTree model files used by the local oracle | 2026-12-15 |

The repository has no separate whole-file version. `TrainingInfo/Version.txt`
provides the producer's product version. Each `Model.key` has separate header
and component written/readable versions. The header reader understands
0x00010001 and 0x00010002, including the assembly-name fields introduced in
0x00010002. It preserves the shared header fields for a newer written version
whose readable version fits. IDV uses a distinct four-part version. The
column TOC decoder supports 1.1.1.4 through 1.1.1.6, with 1.1.1.6 confirmed
on the public schema members.

There is no general component schema to ship. The ZIP parser supplies the
entry and extraction machinery. Handwritten states implement the verified
version-specific .NET BinaryWriter layouts.

## Identification

- ZIP magic plus a central directory containing `TransformerChain/Model.key`,
  `Predictor/Model.key`, or `DataLoaderModel/Model.key` gives a structural
  ML.NET match. A partial ZIP can match on the version-member and model
  path evidence. The `.mlnet` suffix alone is weak evidence. Generic `.zip`
  remains available for other archives.
- `ML\0MODEL` at byte 0 identifies a component, and the probe reports the
  header version when the written-version field is present. The reader
  verifies `LEDOM\0LM` at the declared tail offset.
- `CML\0DVB\0` at byte 0 identifies IDV, and the probe reports its version.
  The tail is the byte-reversed magic. Both fixed signatures were confirmed
  on the public samples (E4).

## Repository file map

Public Iris, 4,513 bytes, has the following outer ZIP layout (E4).

| Offset | Length | Region |
| ---: | ---: | --- |
| 0 | 3,337 | 13 local ZIP entries, including producer version, nine Model.key streams, two IDV schemas and a vocabulary text side stream |
| 3,337 | 1,154 | ZIP central directory |
| 4,491 | 22 | ZIP end of central directory |

The wrapper records payload spans in compressed archive coordinates. It
counts local headers and recognized entries as mapped, and labels unhandled
side streams and the directory/footer opaque in the tree. ZIP entry
timestamps remain in the ZIP metadata. Constituent streams report their own
coverage in uncompressed, extraction-relative coordinates. Mapping a ZIP
member does not imply that every byte of its body was decoded.

## Model.key structures

All numeric fields use little-endian encoding. Microsoft’s header reader
and the three sample archives agree on these fields and extent relationships
(E4–E5).

| Offset | Width | Field |
| ---: | ---: | --- |
| 0 | 8 | `ML\0MODEL` |
| 8 | 8 | Header written and readable versions, u32 each |
| 16 | 48 | Six i64 values giving model block, string table, and string character offsets and sizes |
| 64 | 16 | Model signature and u32 written/readable component versions |
| 80 | 48 | Primary and alternate 24-byte loader signatures |
| 128 | 16 | i64 tail offset and limit |
| 144 | 12 | i64 assembly name offset and u32 byte length, from header v1.2 |
| 144 or 156 | To 256 | Reserved header bytes |
| 256 | Declared model size | Component block |
| End of model block | Declared string table size, if present | Cumulative UTF-16LE byte limits, i64 each |
| End of string table | Declared character size | UTF-16LE character bytes |
| End of previous region | Declared assembly name size, if present | UTF-16LE loader assembly name |
| Tail | 8 | `LEDOM\0LM`, with limit equal to tail plus 8 |
| Limit | Remaining bytes | Opaque trailer, if present |

String IDs are i32 indices, with -1 in nullable fields. Nonempty real tables
occur in the Iris and SDCA transforms. The cumulative offsets are monotone,
even, and terminate exactly at the declared character length. Zero-filled
reserved bytes are marked as padding. Nonzero reserved bytes stay opaque.
The loader name, component versions, producer version, and assembly name
remain available as provenance. The parser never loads the named assembly.

## Tensors and component bodies

- **Linear regression and related linear predictors.** The body starts with
  F32 width, scalar bias, logical feature count, counted i32 index array and
  counted F32 weights. Dense records have no indices. SDCA has 11 F32
  weights in a 64-byte block (E5). Sparse access preserves the encoded
  indices and exposes a dense NumPy view on request.
- **Multiclass linear.** After F32 width, feature count and class count
  come a bias per class, counted CSR row starts, counted column indices,
  and counted F32 weights in row order. Iris has 3 classes, 4 features,
  3 biases, no CSR indices, and 12 weights in an 84-byte block (E5).
  A synthetic CSR fixture verifies reconstruction and validates index
  ranges and row boundaries when materialized.
- **FastTree regression v1.5.** After F32 width and tree count, each
  regression tree carries a type byte, leaf count, maximum output,
  weight, and counted arrays. Arrays include I32 child and split indices,
  categorical split metadata, U32 thresholds, F32 raw and default
  thresholds, and F64 leaf values and training statistics. The ensemble
  ends with an F64 bias, two string IDs and a feature count. The 100-tree
  public record tiles exactly to its declared end (E5).
- **Other component bodies.** The header supplies an exact range. Unhandled
  loader versions and unhandled body tails remain named opaque spans.

Typed arrays hold unloaded byte nodes. Their data offsets are relative to
the `Model.key` extraction. Sparse-array descriptors record stored bytes
and logical shape. Distinct submodel paths keep their own tensor identities.

## Graph and schemas

`TransformerChain` v1.1 stores an i32 count and one i32 scope per child.
Each corresponding repository path is `Transform_NNN/Model.key`. The
view retains nested ordered chains and scopes. Verified copying,
concatenation v1.3, key/value, and regression/multiclass prediction
transformers expose their column names. Concatenation keeps aliases and
source order. Prediction wrappers retain the nested `Model/Model.key`
reference, while trained parameters remain in their own component.
The graph resolves inputs to the preceding version of a column and tracks
rewrites as new tensor identities. It reports unresolved inputs when a
schema is present. Graph outputs are the terminal columns the parser can
derive from verified operations. Opaque components retain their place in
the pipeline.

IDV schema members store a 256-byte header, optional data/metadata regions,
a column table of contents, and the tail signature. The column TOC stores
length-prefixed UTF-8 names and codec descriptors, compression, rows per
block, lookup offsets and metadata TOC offsets. The reader exposes common
scalar types, vector dimensions and `Key2` cardinality. Unknown codec
parameters remain bounded opaque ranges. The verified schema samples have
zero rows. Row blocks and metadata payloads are mapped as opaque.

## Embedded files and dependencies

No external companions are required by the repository. `OnnxModel` and
`TFModel` begin with signed little-endian i32 byte lengths and expose the
following payloads as separate child extractions. The scanner delegates
ONNX to its model parser and TensorFlow GraphDef to the generic protobuf
reader. The 95 MB Model Builder sample was fingerprinted in Phase A only.
Its TFModel declared 102,626,672 payload bytes in a 102,626,676-byte member
(E3). Automated scanner tests use compact framed payloads instead of this
large archive.

## Test vectors

The [lab oracle](../../tests/labs/mlnet/README.md) checks full public model
archives with ZIP and struct alone. The coverage below is for the outer
archive, with recognized component members counted as mapped.

| Sample | Size and SHA-256 | Verified contents | Outer coverage |
| --- | --- | --- | --- |
| IrisClassificationModel.zip | 4,513 B, `35d0da9dd368fb304ba62e8aaa4fda2bf1b955d2a8994cd851b2601621919bf2` | 3 root chain children, nested transforms, 5 input columns, F32 weights `[3,4]` and bias `[3]` | 3,284 / 4,513 (72.77%) |
| SDCAModel.zip | 3,583 B, `847f9654ae174bd071487a9f99f846d123daa2dd9998da60dd2ecdee8353b62b` | Nested chains, 15 training schema columns, linear F32 weights `[11]` and scalar bias | 2,697 / 3,583 (75.27%) |
| FastTreeModel.zip | 78,254 B, `8286f7f531f6fb0658120467d4aafe00baedffaa6df003f2e9d5cc1d75ca9060` | 100 regression trees and a 106,128-byte component model block | 77,368 / 78,254 (98.87%) |

The independent oracle compares the Iris biases and weights, SDCA weights,
and all 100 FastTree leaf arrays by SHA-256. The first FastTree leaf array
has 20 F64 values and hash
`03d944887cd1cf43f64f77985e3a9f403d57674303d972b6b68c2766a364793b`.

## Open questions

- `yannt-fwm` tracks additional component decoders for normalizers, additional tree families,
  and image or ONNX transformer-specific column metadata.
- `yannt-b2m` tracks IDV lookup and metadata indexes and nonempty data blocks.
  The current schema reader exposes the indexes and preserves those
  regions.
- The environment lacks the .NET SDK and access to the Docker daemon.
  Direct ML.NET re-export and runtime value comparison remain unverified.
  The three Microsoft-produced models were checked against the published
  source layout through a separate local byte oracle.

## Usage

Run `pparse mlnet view --print PATH` for the archive or component tree. In
the interactive breakpoint use `obj.graph()`, `obj.schemas()`,
`obj.metadata()`, or `obj.tensors()`. Tensor lookup keys have the form
`component/path/Model.key:weights`.
