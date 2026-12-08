# FORMAT: mlnet

Status: identified   Updated: 2026-12-04
(identified = Phase A sources + a fingerprint check of three public samples; zip directory and the first/last 4 KiB of each member-bearing file only; no full byte-level confirmation)
Blocked: none
Producer(s): ML.NET (`Microsoft.ML`, .NET) `MLContext.Model.Save(...)` / `ITransformer.SaveTo`; ML.NET Model Builder / AutoML / CLI (same writer)   Extensions: `.zip` (samples, docs), `.mlnet` (Model Builder output)   Backlog: TASK-47

Resolution of the task name: "mlnet" is the ML.NET saved-model file: a plain **zip
repository** in which every pipeline component ("transformer", "predictor", "data
loader") owns a folder holding a `Model.key` stream plus optional side streams. The
streams are written with the .NET `BinaryWriter` (little-endian, LEB128-prefixed
strings), NOT protobuf. Statements in `ident/extensions.py` that do not match the
sources: (a) the note "Binary .zip models (contains protobuf + metadata)" is wrong:
the model is ML.NET's own versioned binary layout; protobuf shows up only when a
`TensorFlowTransform` / image-classification transformer embeds a TensorFlow
GraphDef (`TFModel`) or an `OnnxTransform` embeds an ONNX file (`OnnxModel`), verified on
one sample below (`TFModel` starts with a protobuf NodeDef); (b) `.zip` is the generic
zip extension, so identification must use member names; (c) `.mlnet` is confirmed
as the same zip layout by one Model Builder sample (Samples). Not to be confused with
the `.idv` binary DataView format, which appears inside the zip as the `Schema` and
`TrainSchema` members.

Priority note: Phase A: status=identified schema=none netron=yes samples=public blockers=none family=none(zip of per-transformer folders with .NET BinaryWriter streams) effort=M

## Sources
Access date for all: 2026-12-04. Upstream = `https://raw.githubusercontent.com/dotnet/machinelearning/main/...` (repo `https://github.com/dotnet/machinelearning`, MIT license: LICENSE line 1 "The MIT License (MIT)", (c) .NET Foundation and Contributors). Line numbers refer to the files as fetched from `main` on the access date (commit not recorded).

| Source | Kind | Covers | Notes |
| --- | --- | --- | --- |
| Netron `source/mlnet.js` (local checkout dd82f5d) | RE reader, marked "Experimental" (line 1) | Match: zip with a top-level entry named `TransformerChain` or `Predictor`, splitting names on both `\` and `/` (mlnet.js:9-17). Model-header reader (391-440), `Model.key` lookup with `\` fallback (463-478), `TrainingInfo/Version.txt` (320-323), `Schema` / `TrainSchema` IDV reader (644-683), IDV column codecs (2021-2049), TransformerChain (685-699). 79 loader signatures mapped to readers (239-317), many transformer/predictor bodies (700-2337). Embedded `TFModel` (999-1003) and `OnnxModel` (1622-1625) handed to the tf/onnx readers. | MIT. Graph is a linear chain per `TransformerChain`, with nested chains as groups (mlnet.js:62-101). No tensor values are shown. |
| Netron `source/mlnet-metadata.json` | RE | 135-line JSON: display metadata (description, category, attribute names) for a subset of loader signatures | Partial. |
| Netron `test/models.json:3319-3475` | pointer | About 27 public sample models with ML.NET version strings ("ML.NET v1.0.0.0" .. "v3.0.0-preview.23323.1") and source URLs (mostly `dotnet/machinelearning-samples`) | MIT (Netron); samples have their own licenses. |
| Upstream `docs/code/IdvFileFormat.md` | Official spec (IDV only) | Header 256 bytes, offsets 0..48, signature `CML\0DVB\0`, tail signature, version encoding, LEB128/BinaryWriter conventions (lines 20-81) | The only format spec ML.NET publishes. It documents the DataView file, not the model zip. |
| Upstream `src/Microsoft.ML.Core/Data/ModelHeader.cs` | Official source | The 256-byte per-stream header struct, field offsets (lines 34-99), signature constants (21-22), header version constants (25-31) | Authoritative for `Model.key` layout. |
| Upstream `src/Microsoft.ML.Core/Data/ModelLoading.cs`, `ModelSaving.cs`, `ModelLoadContext.cs`, `ModelSaveContext.cs` | Official source | `ModelStreamName = "Model.key"` (ModelLoading.cs:22); string-table ids with -1 = null (ModelLoadContext.cs:140-143); `SaveBinaryStream(name, action)` writes a side stream beside `Model.key` through a `BinaryWriter` (ModelSaveContext.cs:171-183) | |
| Upstream `src/Microsoft.ML.Core/Data/Repository.cs` | Official source | Zip is a `System.IO.Compression.ZipArchive` (lines 292, 310, 466); `TrainingInfo/Version.txt` written first with the product version (299-304, 426-440); entry-name normalisation to the OS directory separator (220-224, 272) and the backslash fallback for "old zip files" (523-525) | Explains the `\` separators seen in samples. |
| Upstream `src/Microsoft.ML.Data/Utilities/ModelFileUtils.cs` | Official source | Top-level directory names `Predictor`, `DataLoaderModel`, `TransformerChain`, `TrainingInfo` (26-31); `FeatureNames.bin`, role-mapping file (212, 253) | |
| Upstream `src/Microsoft.ML.Data/Model/ModelOperationsCatalog.cs` | Official source | Public `Save`: writes `TransformerChain` through `ModelSaveContext.SaveModel` plus an optional `Schema` entry (`SchemaEntryName = "Schema"`, line 20; 83-92, 122-134) | |
| Upstream `src/Microsoft.ML.Data/DataLoadSave/TransformerChain.cs` | Official source | Chain body: int32 count, then per transformer int32 scope and a child folder `Transform_NNN` (lines 60, 187-202) | |
| Upstream `src/Microsoft.ML.Core/Utilities/Stream.cs` | Official source | `WriteByteArray`/`ReadByteArray`: int32 length prefix then raw bytes (112-126, 649-656) | Used for the embedded `OnnxModel` entry (`OnnxTransform.cs:424`, read at 167). |
| Upstream `src/Microsoft.ML.OnnxTransformer/OnnxTransform.cs` | Official source | Loader signature `OnnxTransform` (116), `OnnxModel` side stream (167, 424) | One transformer only; the other ~70 loader signatures were not read upstream (the Netron reader was used for their field lists). |

Not consulted: Microsoft Learn pages on saving/loading models (content duplicates the API above); no vendor-confidential material used.

## Versions
| Format version | Producer versions | Differences from previous | Samples |
| --- | --- | --- | --- |
| No whole-file version. Three independent version layers: (1) the 256-byte `Model.key` header version: `VerWritten`/`VerReadable` (current writer 0x00010002, minimum readable 0x00010001; the 0x00010002 step "Added AssemblyName", ModelHeader.cs:25-31); (2) a per-component `ModelVerWritten`/`ModelVerReadable` (header 0x4C-0x4F; each loader branches on them, e.g. Netron mlnet.js:648-652, 1040, 1637); (3) the IDV file version (u64, 1.1.1.6 in the samples; 1.1.1.4 is the oldest supported, IdvFileFormat.md:76-81). | `TrainingInfo/Version.txt` records the producing ML.NET product version: Netron's test list shows "1.0.0.0", "1.0.27701.1", "1.2.27902.10", "1.3.28006.10", "1.4.28230.4", "1.4.28305.1", "1.5.28926.5", "3.0.0-preview.23323.1" (models.json:3319-3475). | Per-component versions increase over time with fields added; see Structures. | Iris/SDCA samples: `Version.txt` = `1.0.0.0`; Model Builder sample: `3.0.0-preview.23323.1+<git sha>` (fingerprint check). |

## Samples
All downloaded to the scratchpad (`mlnet-samples/`); only zip directory + head/tail bytes read, never uploaded. Zoo-style samples are the `dotnet/machinelearning-samples` repo (license MIT per that repo's convention: unconfirmed, LICENSE not read) and a personal GitHub repo (license unknown, do not redistribute).

| File | sha256 | Size | Version | Source | License | Produced by |
| --- | --- | --- | --- | --- | --- | --- |
| IrisClassificationModel.zip | 35d0da9dd368fb304ba62e8aaa4fda2bf1b955d2a8994cd851b2601621919bf2 | 4513 | Version.txt 1.0.0.0 | https://raw.githubusercontent.com/dotnet/machinelearning-samples/master/samples/csharp/getting-started/MulticlassClassification_Iris/IrisClassification/MLModels/IrisClassificationModel.zip | unconfirmed (MIT repo) | ML.NET sample app, 13 entries |
| SDCAModel.zip | 847f9654ae174bd071487a9f99f846d123daa2dd9998da60dd2ecdee8353b62b | 3583 | Version.txt 1.0.0.0 | https://raw.githubusercontent.com/dotnet/machinelearning-samples/master/samples/csharp/getting-started/Regression_BikeSharingDemand/BikeSharingDemand/MLModels/SDCAModel.zip | unconfirmed (MIT repo) | as above, 9 entries, no `Schema` entry |
| MLModel1.mlnet | not computed (only 4 KiB head + 4 KiB tail fetched by HTTP Range) | 95464183 (do not download whole) | Version.txt `3.0.0-preview.23323.1+8858ab6466300641ae6c82a7116675956871c895` | https://github.com/joesatriani10/Image-Recognition/raw/master/Image%20Recognition/MLModel1.mlnet | unknown | Model Builder (Netron-listed), image classifier with embedded `TFModel` |

Other public samples: the Netron list above (about 27 files, mostly 2-80 KB; `FastTreeModel.zip` is 78254 bytes, not examined beyond its size). To generate small ones: a few lines of C# (`mlContext.Model.Save(model, schema, "model.zip")`, needs the .NET SDK + `Microsoft.ML` NuGet: toolchain, not a blocker; not tried). Local samples: none in `tests/data` or `tests/labs` (searched `*.mlnet`; `grep -il mlnet` hits only `ident/extensions.py`).

## Schema and family
- Schema: none. No `.proto`/`.fbs`. The layout is the hand-written C# `Save`/`Load` code of each component; the only published spec is IDV (`IdvFileFormat.md`, MIT). Nothing to ship.
- Netron reader: yes (`source/mlnet.js`, `source/mlnet-metadata.json`), covering 79 loader signatures. Useful as a field-order cheat sheet for the common transformers; it throws on unknown signatures (mlnet.js:382-386).
- Family: no catalog row fits well. It is a zip (copy `lazy/zip`) of many small members, each a self-describing binary stream (256-byte header + model block + UTF-16 string table + tail marker); the stream parser is new and small (closest template: `lazy/om` header/partition offsets or `lazy/gguf` for typed readers). Embedded `TFModel` (protobuf GraphDef) and `OnnxModel` (ONNX) should be parsed with the existing `lazy/protobuf` / `lazy/onnx`.

## Identification
- Container: zip (`PK\x03\x04` at 0; EOCD in the last 4 KiB; E4 on all three samples, central directory entirely inside the last 4 KiB for the two small ones and for the 95 MB one). Entry names use backslash as separator (`TransformerChain\Transform_000\Model.key`): all three samples (E4); upstream normalises `/` to the OS separator when writing and falls back to `\` when reading (Repository.cs:220-224, 523-525), so Linux-written files may use `/` (unconfirmed; none seen). Netron accepts both (mlnet.js:12-13).
- Zip properties seen (E4): version-made-by 0x14 (zip 2.0, MS-DOS attributes), general flags 0 (no data descriptor), method 8 (deflate) for every member including the 95 MB `TFModel`, no zip comment. The first entry is `TrainingInfo\Version.txt`, followed by the leaf-first order (a child folder's entries before its parent's `Model.key`) with `TransformerChain\Model.key` last or second last, then `Schema` last (ZipArchive writes entries in creation order; consistent with RepositoryWriter queueing closed streams, Repository.cs:293-294: unconfirmed).
- Signature rule (Netron): any entry whose first path component is `TransformerChain` or `Predictor` (mlnet.js:12-14). Sources also name `DataLoaderModel` (ModelFileUtils.cs:27). Stronger: the entry `<dir>\Model.key` exists and its decompressed first 8 bytes are `4D 4C 00 4D 4F 44 45 4C` (`ML\0MODEL`, little-endian u64 0x4C45444F4D004C4D, ModelHeader.cs:21) (E4, two `Model.key` members decoded in Iris) and the 8 bytes at `FpTail` (header offset 0x80) are `LEDOM\0LM` (ModelHeader.cs:22; Netron mlnet.js:445) (E4).
- Cheap structural checks on a `Model.key` (decompressed, usually 400-600 bytes, i.e. cheap): `VerWritten >= VerReadable`; `FpModel = 0x100`; `FpModel + CbModel <= FpTail`; `FpTail + 8 = FpLim = stream length` (E4: `FpTail`=440, `FpLim`=448, length 448 for the `TransformerChain\Model.key` of Iris); loader signature = NUL-padded ASCII at 0x50 (e.g. `TransformerChain`, `MulticlassLinear`).
- `Schema` / `TrainSchema` members start `CML\0DVB\0` and end with the 8 bytes `\0BVD\0LMC` at the tail offset (E4, Iris `Schema` 446 bytes: ToC offset 256, tail offset 438, 0 rows, 5 columns; IdvFileFormat.md:59-74).
- Distinguish from: other zips (PyTorch `data.pkl`, ONNX-in-zip, DL4J `configuration.json`/`coefficients.bin`, Keras `.keras`): the discriminator is the `Model.key` + `ML\0MODEL` pair. A stand-alone `.idv` file (not a zip). `.mlnet` is also the name Model Builder uses for its zip output (sample 3); do not confuse with the `.mbconfig` JSON that Model Builder keeps beside it (unconfirmed, not read).
- Probe design: Rank.STRUCTURE on zip with entry `TransformerChain\Model.key` (or `Predictor`), STRONG after the `ML\0MODEL` + tail check; Rank.EXTENSION is useless for `.zip`, weak for `.mlnet`. Weak signals: first entry `TrainingInfo\Version.txt`, `Schema` entry present.

## File map
Not covered in breadth pass, except what sources state. Outer: zip, one directory tree.

Entry tree as seen (E4, entry names verbatim, `\` separators; Iris, 13 entries, in file order):
`TrainingInfo\Version.txt`; `TransformerChain\Transform_000\Vocabulary\Terms.txt`, `...\Vocabulary\Model.key`, `...\Transform_000\Model.key`; `TransformerChain\Transform_001\Transform_000\Model.key`, `...\Transform_001\Model.key`; `TransformerChain\Transform_002\Transform_000\Model\Model.key`, `...\Transform_000\TrainSchema`, `...\Transform_000\Model.key`, `...\Transform_001\Model.key`, `...\Transform_002\Model.key`; `TransformerChain\Model.key`; `Schema`.
Reading: `TransformerChain\Model.key` has model block `03 00 00 00 | 07 00 00 00 | 07 00 00 00 | 07 00 00 00` = count 3 then three scope ints (7 = Everything, TransformerScope enum, TransformerChain.cs:28; Netron comment "1 Training, 2 Testing, 4 Scoring", mlnet.js:693) (E3: count equals the three `Transform_00n` folders). Folder `Transform_NNN` = child i (TransformerChain.cs:60). A predictor transformer has a `Model` sub-folder (its trained model parameters) and an optional `TrainSchema` IDV member (mlnet.js:814-818). SDCAModel is similar without a `Schema` entry (E4): the input schema is optional (ModelOperationsCatalog.cs:127-129).

Each `Model.key`, per ModelHeader.cs and confirmed against Iris `TransformerChain\Model.key` (E4) and `...\Model\Model.key` (E4); all little-endian:

| Offset | Length | Name | Type/Encoding | Evidence | Parsed? |
| --- | --- | --- | --- | --- | --- |
| 0x00 | 8 | Signature | `ML\0MODEL` | E4 | no |
| 0x08 | 4 | VerWritten | u32 (0x00010002 in all samples) | E4 | no |
| 0x0C | 4 | VerReadable | u32 (0x00010002) | E4 | no |
| 0x10 | 8 | FpModel | i64 = 0x100 in samples | E4 | no |
| 0x18 | 8 | CbModel | i64 (16 for the chain, 84 for the `MulticlassLinear` model; see sample numbers below) | E4 | no |
| 0x20 | 8 | FpStringTable | i64, 0 if no strings (0 in the samples, strings unused) | E4 | no |
| 0x28 | 8 | CbStringTable | i64, n strings x 8 bytes | sources only | no |
| 0x30 | 8 | FpStringChars | i64 | sources only | no |
| 0x38 | 8 | CbStringChars | i64 (UTF-16 chars) | sources only | no |
| 0x40 | 8 | ModelSignature | ASCII, e.g. `XF\0CHAIN`, `MCLINEAR` | E4 | no |
| 0x48 | 4 | ModelVerWritten | u32 (0x00010001 in samples) | E4 | no |
| 0x4C | 4 | ModelVerReadable | u32 | E4 | no |
| 0x50 | 24 | LoaderSignature | NUL-padded ASCII (`TransformerChain`, `MulticlassLinear`) | E4 | no |
| 0x68 | 24 | LoaderSignatureAlt | NUL-padded ASCII (all NUL in samples) | E1 | no |
| 0x80 | 8 | FpTail | i64: offset of the 8-byte `LEDOM\0LM` | E4 | no |
| 0x88 | 8 | FpLim | i64: end of stream (= FpTail + 8) | E4 | no |
| 0x90 | 8 | FpAssemblyName | i64, 0 if none | E4 | no |
| 0x98 | 4 | CbAssemblyName | u32 | E4 | no |
| 0x9C | to 0xFF | unused | dead space, "undefined content" (IdvFileFormat.md:50-55 states this for IDV; for ModelHeader the struct is `Size = 0x100`, line 99) | E1 | no |
| FpModel | CbModel | model block | component-specific `BinaryWriter` bytes | E3 (chain: 16 bytes = 4 x i32) | no |
| var. | var. | string table (i64 limits) then UTF-16 chars | only if FpStringTable != 0 | sources only | no |
| FpAssemblyName | CbAssemblyName | assembly name | UTF-16 per ModelHeader.cs:87-98 comment; in the samples the bytes decode as UTF-16LE (`Microsoft.ML.Data, Version=1.0.0.0, ...`, 168 / 192 bytes) | E4 | no |
| FpTail | 8 | tail | `LEDOM\0LM` | E4 | no |

Sample numbers (Iris): chain `Model.key` 448 bytes: model block 16 at 256, assembly name 168 at 272, tail at 440; `MulticlassLinear` `Model.key` 540 bytes: model block 84 at 256, assembly name 192 at 340, tail at 532. Region order here is header, model block, (string table, chars), assembly name, tail, so every byte is accounted for by FpModel/CbModel/FpAssemblyName/CbAssemblyName/FpTail/FpLim (E3: 256+16+168+8 = 448 and 256+84+192+8 = 540).

## Structures
- Primitive encodings (BinaryWriter, IdvFileFormat.md:28-46; Netron reader `string()` = LEB128 length + UTF-8, mlnet.js:608-621): little-endian numbers; strings LEB128-length-prefixed UTF-8; within model blocks, strings are mostly written as int32 ids into the stream's string table (`ModelHeader.string()`, mlnet.js:455-460; ModelLoadContext.cs:140-143, -1 = null). Model blocks of components in the samples have an empty string table (E4), so ids are absent there.
- Model blocks per component are version-dependent and listed only through Netron, unconfirmed on bytes except two cases: TransformerChain (above, E3) and the multiclass linear predictor block of Iris (starts `04 00 00 00` (float size = 4: `cbFloat`, mlnet.js:982-985), `04 00 00 00` (number of classes, unconfirmed), `03 00 00 00`, then float32 data: E1).
- Embedded model streams: `...\Model\TFModel` (ImageClassification) and `OnnxModel` use a `WriteByteArray`: int32 length then raw bytes (Stream.cs:112-126; Netron reads uint32, mlnet.js:998-1003, 1622-1626). Verified on the Model Builder sample (E3): decompressed `TFModel` usize 102626676 = 4 + int32 value 102626672 read from the first 4 bytes (E3), followed by protobuf bytes (`0A 49 0A 05 "input" 12 0B "Placeholder" ...`, a GraphDef NodeDef, E1).
- IDV (`Schema`, `TrainSchema`, `Schema.idv`): 256-byte header (IdvFileFormat.md:57-65): u64 signature `CML\0DVB\0`, u64 version, u64 compatible version, i64 table-of-contents offset, i64 tail offset, i64 row count, i32 column count; ToC entries per column: name (string), codec load name (string), codec parameterization (LEB128 length + bytes), compression kind (byte, 0 none / 1 deflate), rows per block (LEB128), lookup table offset (i64) (IdvFileFormat.md:90-98, Netron mlnet.js:657-681; the Netron reader treats the metadata offset as i64 for the version seen; the doc has version-dependent fields at 99-100, not fully read).
- Netron-listed loader signatures (79; names are 8-24 ASCII chars): `TransformerChain`, `CompositeLoader`/`PipeDataLoader`, `BinaryLoader`, `TextLoader`, `ConcatTransform`, `CopyTransform`, `Normalizer`, `TermTransform`, `KeyToValueTransform`, `NgramTransform`, `TokenizeTextTransform`, `OnnxTransform`, `TensorFlowTransform`, `ImageClassificationTrans`, `ImageLoaderTransform`, `FastTreeBinaryExec`, `FastTreeRegressionExec`, `LightGBMBinaryExec`, `Linear2CExec`, `LinearRegressionExec`, `MultiClassLRExec`, `KMeansPredictor`, `pcaAnomExec`, `MFPredictor`, `IidSpikeDetector`, `SSAModel`, ... (mlnet.js:239-317; many more not enumerated here).

## Tensors
- No dedicated tensor table. "Tensors" in this format are three things: (a) IDV column types of `Schema`/`TrainSchema` (codec names `Boolean`, `Single`, `Double`, `Byte`, `Int32`, `UInt32`, `Int64`, `TextSpan`, `VBuffer` with item type and dims, `Key`/`Key2` with item type and count: Netron mlnet.js:2028-2045, dtype map at 189-196; incomplete: the full codec set in `CodecFactory.cs` was not read); (b) linear/tree/PCA/k-means predictor parameters inside model blocks, as inline arrays of float32/float64 (float size recorded as int32 4 or 8 at the start of many predictor blocks, mlnet.js:968-987; unconfirmed beyond Iris); (c) embedded TF/ONNX model files (above), which carry their own tensors.
- Metadata for (b) is positional inside the component's model block: no names, no offsets table; offsets are derived by replaying the Load code (version-gated). Lengths: arrays are generally int32 count + elements (unconfirmed generally).
- dtype mapping to registry (decision-2): Boolean->BOOL, Byte->U8, Int32->I32, UInt32->U32, Int64->I64, Single->F32, Double->F64, TextSpan->STRING-like (text, not a tensor dtype), Key/Key2 -> key (unsigned index with a cardinality; no registry dtype). Names from Netron's map (mlnet.js:189-196); registry names are the project's, not checked here. No float16/bfloat16/int8-quantised tensors in ML.NET's own parameters; those only occur inside embedded TF/ONNX models.

## Graph
- ML.NET pipelines are a tree of transformers, not a dataflow graph: `TransformerChain` (ordered list of children, each with a scope) may nest (Netron flattens nested chains, mlnet.js:85-101). Edges are by column NAME: each transformer lists input and output column names (strings via string table), and the same name rewritten by a later transformer shadows the earlier one (Netron renames duplicates, mlnet.js:62-80).
- Predictors: the last transformer is a `*PredictionTransformer` whose `Model` sub-folder holds the trained parameters (calibrators nest further: `CaliPredExec` etc.). Ensembles use `SubPredictor_NNN` folders (OVA, mlnet.js:1673-1687; `SubPredictor_NNN` at 1682).
- Embedded graphs: `TFModel` (TensorFlow GraphDef), `OnnxModel` (ModelProto): Netron opens them with its tf/onnx readers (mlnet.js:341-366).
- No subgraphs or control flow of its own.

## Provenance metadata
- `TrainingInfo\Version.txt`: UTF-8 text, product version, CRLF (E4: `1.0.0.0\r\n` 9 bytes in Iris/SDCA; `3.0.0-preview.23323.1+<40-hex git sha>\r\n` in the Model Builder sample), written by `GetProductVersion` (Repository.cs:301-304, 426-440).
- Per-stream assembly-qualified name of the loader's assembly (`Microsoft.ML.Data, Version=..., PublicKeyToken=cc7b13ffcd2ddd51`, E4) at `FpAssemblyName`.
- Zip entry timestamps; `FeatureNames.bin`, role-mapping file under `TrainingInfo` (ModelFileUtils.cs:212, 253; not seen in samples).

## Companion files and dependencies
- No companion files: everything is inside the zip. Model Builder may keep a `.mbconfig` next to `.mlnet` (unconfirmed, not read).
- Containers: zip (done, `lazy/zip`, incl. zip64; note the backslash entry names, see open question 4); protobuf (done, for embedded TF GraphDef) and ONNX parser exist. No pparse-cont task needed: there is no container type here that pparse lacks. IDV and `Model.key` need small new stream states (not containers).
- Embedded ONNX/TF payloads are inside deflated members of up to ~100 MB: random access needs the codec layer and the `int32` length prefix handling (opaque `embedded:onnx` / `embedded:tf-graphdef` regions).
- No encryption. Possible compression: the zip's deflate; IDV blocks may be deflate-compressed per column (compression byte).

## Schemas
None shipped (no schema exists; IDV spec is prose).

## Inferences
Fingerprint check, 2026-12-04, three public samples (Iris and SDCA are 4.5 KB and 3.6 KB, so their full bytes lie within head+tail 4 KiB; MLModel1.mlnet: only 4 KiB head and 4 KiB tail via HTTP Range):
- I1 (E4): all three are zips; entries are listed in Samples/File map; entry names use `\`; deflate; flags 0; made-by 0x14; no comment. Netron's match rule (`TransformerChain` first component) holds for all three.
- I2 (E4): Iris `Model.key` members start `ML\0MODEL`; header fields match ModelHeader.cs offsets exactly (VerWritten 0x00010002, FpModel 0x100, ModelSignature `XF\0CHAIN` = `TransformerChain`, loader signature at 0x50, `LEDOM\0LM` at FpTail, FpLim = length). Four independent consistency checks (E3): 256+CbModel+CbAssemblyName+8 = length for two members; chain count 3 = number of `Transform_00n` sibling folders; scopes 7.
- I3 (E4): Iris `Schema` member is IDV (`CML\0DVB\0`, version bytes `06 00 01 00 01 00 01 00` = u64 0x0001000100010006 = 1.1.1.6 under the u64 reading of IdvFileFormat.md:76-78, compatible version equal, ToC 256, tail 438 with `\0BVD\0LMC`, 0 rows, 5 columns).
- I4 (E3): Model Builder sample: central directory (11 entries) in the last 4 KiB; `TransformerChain\Transform_001\Model\TFModel` compressed 95460872, usize 102626676; first 4 decompressed bytes = int32 102626672 = usize - 4; the next bytes are protobuf. This confirms `.mlnet` = same zip layout, and the int32-prefixed embedded byte array. Counter-evidence: Netron reads the length as uint32 (same bytes when < 2 GiB); the int32 limit means models over 2 GiB cannot be embedded (Stream.cs:123, 653).
- Negative finding: `.mlnet` was suspected to be a different (e.g. protobuf) container; it is not (I4). No other contradiction with `ident/extensions.py` except the "protobuf + metadata" note (see top).

## Open questions / next session
1. Model-block layouts per component beyond the TransformerChain and IDV: take Netron's reader as a field-order draft, but confirm each against upstream `Save`/`Load` code and samples (version-gated). Prioritise: `TransformerChain`, `ColumnConcatenating`, `Normalizer`, `ValueToKey`, linear predictors, `FastTree*` ensembles, ImageClassification/TF/ONNX, `OnnxTransform`.
2. IDV details: ToC entry layout across versions 1.1.1.4-1.1.1.6 (the doc lists version-gated fields at IdvFileFormat.md:99+ that were not read), `CodecFactory.cs` codec set, block/lookup-table layout (only needed if data rows are stored: `Schema` has 0 rows; `.idv` data-view files are a separate task).
3. String table content: all sampled `Model.key` members had FpStringTable = 0, so the table (ModelHeader.cs:44-60) is unconfirmed on bytes; find a sample with strings (text pipelines: `ngram.zip`, `termlookup_with_key.zip` from the Netron list).
4. pparse zip: check that `lazy/zip` handles entry names with literal backslashes (no directory semantics) and decides directory structure for `\` and `/`; also mixed-case lookups (Repository.cs:508-510 uses lower-cased path map for temp files only).
5. Whether Linux/macOS-written zips use `/` separators (Repository.cs:224, 272 suggest `Path.DirectorySeparatorChar`); Model Builder on Windows wrote `\` (I1).
6. Zip entry order and why leaf-first (RepositoryWriter queue, Repository.cs:293-294): read RepositoryWriter's `Flush`/`Commit` to state the rule.
7. `.mlnet` vs `.zip`: is there any header difference? (I4 says no); look for the `.mbconfig` companion and whether Model Builder adds other zip members.
8. Conflict with `ident/extensions.py`: replace the "protobuf + metadata" note; keep `.zip` as a weak candidate only.
9. Larger ML.NET releases (v2, v3, v4): any new `ModelHeader` version (ModelHeader.cs says 0x00010002 is current on `main`; the `Model.key` header version written by the Model Builder 3.0 sample was not checked: only its `Version.txt` and the `TFModel` prefix were decompressed).

## Test vectors
- IrisClassificationModel.zip (4513 B): 13 entries; EOCD at 4491, central directory 1154 bytes at 3337; `TransformerChain\Model.key` usize 448, signature `XF\0CHAIN`, count 3, scopes 7,7,7; `Schema` usize 446, 5 columns; `...\Transform_002\Transform_000\Model\Model.key` usize 540, loader `MulticlassLinear`, model block 84 bytes. Coverage: zip structure + two `Model.key` headers; remaining model blocks not mapped.
- SDCAModel.zip (3583 B): 9 entries; EOCD at 3561, central directory 864 bytes at 2697; no `Schema` entry.
- MLModel1.mlnet (95464183 B): 11 entries; central directory 916 bytes at offset 95463245; `TFModel` local header at 794, compressed 95460872, usize 102626676, int32 prefix 102626672; `Version.txt` usize 64.
