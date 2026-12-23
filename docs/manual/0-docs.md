# Progressive Parsing

## Purpose

In brief, I wanted a framework for parsing incomplete data. A real world example is that I have a tar.gz that contains a zip file that contains a file I want to extract. Perhaps the files was truncated or corrupted halfway through the tar.gz, cutting part of the zip file off as well. With what data we have left, we should be able to:

1. Decompress the GZ as much as possible. Keeping partial results!
2. Extract as many of the tar entries as possible. Keeping partial or truncated results!
3. Assuming we have some of the zip file, extract as many of the zip entries as possible, independent of the footer index! And keeping partial and truncated results!

I've found that, in practice, parsers are written or generated with the assumption that both the raw data and the parsed data must fit into memory all at once. This is a great model if we're talking about small collections of network packets. But when we want to parse large archives and other binaries, we need to reconsider how we manage the parsed data.

Complimenting the parse-ability of a partial file, pparse also aims to be able to parse very large datasets on consumer level hardware. For example, I want to be able to efficiently parse a 200GB file on a machine with 16GB of space. If you consider, conceptually, a very large file can only ever be truncated in a low memory system, and therefore should match the same model well.

- Assumption: We have enough disk space to hold all of the data we'll be parsing.
- Assumption: None of the data we are parsing will change while parsing.

## Concepts

### Synopsis

- **Data** - File descriptor server.
- **Reader** - API for access data from `Data`
- **Cursor** - `Reader` that only represents offset into `Data`
- **Range** - `Reader` of subset of `Data` data with bounds checking.

- **Extraction** - Data not parsed by `Parser` or data to be parsed by `Parser`.
- **BytesExtraction** - Extraction backed by `Data`
- **FolderExtraction** - Extraction backed by virtual file system scope. (**Not implemented**).
- **Parser** - Base class for `Parser` classes.

- **Node** - Base class for `Parser` result node tree nodes.
- **NodeContext** - Base class for `Node` context references (req'd data during parsing.)

### File Descriptor as Data Server

The fundamental idea is that we want a single file descriptor for a single file. Seeking to different parts of the file and having the raw data available for reading is the job of the Linux kernel's file page cache. We don't want to re-implement this because it is a very mature and rock solid code base. Windows file page cache is trash and I'd advise using a VM or WSL.

Right, so that file descriptor is managed by a `Data` object. The `Data` object is a server of sorts that is the only code allowed (by convention) to access the raw data of the file directly. By design, users will never actually call `Data` directly. Instead, a user will `open()` a `Reader` object from `Data`. Think of the `Reader` as a userspace file descriptor. The `Reader` object is what the user will use to `read()`/`tell()`/`seek()` from `Data`. In summary, files are represented as `Data` objects and access to file data is through `Reader` objects.

Looking at `Reader` a bit more, there are two differents types of `Reader`s. The first is what we call a `Cursor`. The `Cursor` tracks the `Data` object its associated with and the _current_ offset into the raw data. Another type is the `Range` object. The `Range` tracks its own `Cursor` as well as the start offset, end offset, and length of the data relevant to the _range_ of data. One way to look at this is the cursor is a pointer to some location in the `Data` while in contrast the `Range` is a selection of data. When reading from a `Range`, you are restricted to the data between the start offset (inclusive) and end offset (exclusive). The `Cursor` object is limited only by the size of data represented with `Data` (i.e. offset 0 to length of data).

### Parsers and Extractions

The `Data`/`Reader`/`Cursor`/`Range` are objects for accessing the raw data. But we need a way to process the raw data. `Parser` objects are responsible for driving the reading and interpretation of the data read. `Parser`s, by design, parse `Extraction`s. An `Extraction` is a named chunk of data that can or can't be parsed. `Parser` objects decide what they are willing to parse. When they parse an `Extraction` and find data they have choosen not to parse, they can optionally create a child `Extraction` for other parsers to attempt to parse. This operation can continue recursively until there is not more data to process.

For example, with an `Extraction` created from a `Range` of `Data`:

- We can give the `Extraction` an array of `Parser` classes to match the data.
- If the `Parser` thinks it can parse the data, it will process the `Extraction`.
- `Parser` will place parsed results in the `Extraction`'s parser specific result slot.
  - Note: Multiple parsers can parse the same `Extraction` data.
- Embedded data within an `Extraction` becomes a child `Extraction`.

At this point, we can envision an `Extraction` tree from the original example, where a Gz extraction has a Tar extraction child. The Tar extraction then has a Zip extraction child along with extraction children for all other tarball entries. The Zip extraction would then have child extractions for all of its entries.

Example Tree:

  - Gz Extraction
    - Tar Extraction
      - Tar File #1 Extraction
      - Tar File #2 Extraction (Zip File)
        - Zip File #1 Extraction
        - Zip File #2 Extraction
      - Tar File #3 Extraction

Each of the extractions can have its own set of parsers or derive a parser registry from its parent `Extraction`.

### Parser Results

`Extraction`s are the unparsed data that a parser can parse _or_ the embedded data that a parser has found that it is not able to parse. Data that the `Parser` object is able to make sense of is put into an `Extraction` object's parser specific results. The results are intended, by convention, to be a tree of Nodes. Typically these Nodes have a `value` member that is a duck typed array, duck typed map, or duck typed scalar value. The duck typing drastically simplifies the code maintenance.

A node's `value` member can be a specific `UNLOADED_VALUE`. `UNLOADED_VALUE` indicates that the parser is able to parse the data, but has either skipped parsing or unloaded the data to save space. Unloading unused data is a key design of being able to process data that is larger than the system memory. The Node plus a Parser should be able to re-parse (i.e. `load()`) the data back into memory on demand.

`Node` objects are specifically designed to minimize footprint. Most `Node` objects will have a `Reader` (e.g. a `Range`), and a `NodeContext` reference. All of the parser's stateful data is kept in the `NodeContext` object. When a `Node` is no longer being actively processed for parsing, its `NodeContext` is erased to save memory.

We keep the `Node` object as minimal as possible for each `Parser` because there could be many thousands of instances in memory at once. If we know that a subclass of `Node` will only exist a handful of times, more references can be stored within the object without bloating memory. For example, an initial `NodeInit` object that will only ever exists as the _root_ of the node tree can have as many attributes as we need without too much worry.

### Node Linkage Strategies

When designing the node tree, different formats will have different demands, especially during the parsing or scanning phase. If we want to minimize the memory footprint, we should only create strong references to parents and weak references to children in the tree nodes themselves. With downward weak references, the garbage collector will eat up everything we don't have an explicit strong reference to. (For example, we can hold onto a single leaf node we care about to protect it from GC, but all other leaves and intermediate nodes will be freed). If we want to refetch the node after its been freed, we simply re-`load()` it.

There is also the traditional use of strong references everywhere. In this case, we must explicitly design options or scheme for when to skip or release node data we don't need. A couple simple examples might be:

- A table of references that age off.
- A user provided filter to determine what to exclude or include.
- A lazy parser that holds everything forever but only after the first access.


## Generic Parser Patterns

When writing a new parser, because of the iterative nature of pparse, we always start with a state machine design. The state of the state machine is kept in the `NodeContext` object. As the state machine processes different parts of the format, it fills out the node tree in a way that compliments the format. Often this means building a stack based list of nodes that are processed in a depth-first fashion.

All parsers are expected to go through a scanning phase when initially loaded. The intention here is to grab enough of the structure data to give users something to dereference. Ideally this means all of the members of the first level map of the node tree. In the case of length delimited formats like MsgPack and Protobuf, this can be very efficient. For formats like JSON and Pickle, you are forced to traverse the entire format to get the top level map keys, which is not efficient.

FlexBuffers is the other way round: it is encoded from leaf to root, so its parser needs the end of the data and walks backwards from there (see below).

## FlexBuffers Format

FlexBuffers is the schema-less binary encoding of the FlatBuffers project. `thirdparty.pparse.lazy.flexbuffers` starts at the root trailer at the end of the data and follows backwards offsets, reading only what it is asked for, so it also works on the tail of a sparse file. It has no magic or extension and is mostly embedded in another file: use `Parser.from_reader` over that byte range. The `Flexbuffers` view (`pparse flexbuffers view PATH`) lists the located regions and the opaque rest. Details are in `docs/formats/FORMAT-flexbuffers.md`.

## MessagePack Format

MessagePack is a self-describing stream of tagged values with no header or magic. `thirdparty.pparse.lazy.msgpack` parses it into a list of top-level objects and leaves large str, bin and ext payloads unloaded. The `Msgpack` view (`pparse msgpack view PATH`) lists payload offsets and byte coverage. Details are in `docs/formats/FORMAT-msgpack.md`.

## BSON Format

BSON documents are length-prefixed lists of typed, named elements. `thirdparty.pparse.lazy.bson` parses a file into a list of top-level documents and leaves large strings and binaries unloaded. The `Bson` view (`pparse bson view PATH`) lists payload offsets and byte coverage. Details are in `docs/formats/FORMAT-bson.md`.

## UBJSON Format

UBJSON is a binary form of JSON with typed markers and packed typed arrays. `thirdparty.pparse.lazy.ubjson` parses a file into a list of top-level values and keeps each typed array as one byte range. The `Ubjson` view (`pparse ubjson view PATH`) lists typed arrays and byte coverage. Details are in `docs/formats/FORMAT-ubjson.md`.

## Protocol Buffers Text Format

`thirdparty.pparse.lazy.protobuf_text` reads `.pbtxt`, `.prototxt` and `.nntxt` documents. The
`ProtobufText` view preserves repeated field occurrences and scalar spellings. Use
`pparse protobuf-text view --print PATH` to print the tree.
See [FORMAT-protobuf-text.md](../formats/FORMAT-protobuf-text.md) for the value layout and probe behavior.

## ELF Format

`thirdparty.pparse.lazy.elf` maps ELF32 and ELF64 libraries, objects and executables in either byte order.
Use `pparse elf view PATH` to inspect the tree. The `Elf` view locates sections and symbols without executing
the file. `symbol_reader("__tvm_dev_mblob")` returns a bounded reader for the TVM payload in a Linux library.
`coverage()` counts bytes with known bounds. `regions(decoded=True)` shows the understood structures and
names opaque payloads where their bounds are known. `decoded_coverage()` reports the corresponding byte totals.
See [FORMAT-elf.md](../formats/FORMAT-elf.md) for supported structures and examples.

## Mach-O

Use `pparse macho view --print PATH` to inspect native macOS images.
The `MachO` view maps sections and uses the classic symbol table and dyld
exports to find bounded native data ranges. `symbol_reader(name, length)`
accepts the on-disk linker name and an optional verified object length.
Universal images expose their architectures through `architectures()`
and open each thin image through `slice(index)`.
[Mach-O format reference](../formats/FORMAT-macho.md)

## Portable Executable (PE)

Use `pparse pe view --print PATH` to inspect PE32 and PE32+ Windows images.
The `Pe` view opens raw sections and file-backed RVAs. For a named or
ordinal export, `export_reader(symbol, length)` opens a bounded byte range.
When length is omitted, the range ends at the end of the file-backed
mapping. Use a format-proven length to read an individual exported object.
[PE format reference](../formats/FORMAT-pe.md)

## TensorRT Plans

Use `pparse tensorrt view --print PATH` for raw and Ultralytics-wrapped
TensorRT engines. The view reports the serialization revision, SDK producer
version, exporter metadata, and extraction-relative byte ranges. Compiled
payloads are available through bounded region readers. The scanner exposes
verified embedded PE images as child extractions. See the
[TensorRT format reference](../formats/FORMAT-tensorrt.md).

Use `pparse tensorrt payload --print PATH` to inspect supported modern
`NGNE` tensor metadata, indexed weight storage and embedded CUDA bundles in
`NGNE` and the `NAEL` DLL.

## CUDA Fatbinaries

Use `pparse cuda-fatbin view --print PATH` to inspect a standalone bundle.
The scanner traverses bounded bundles in ELF `.nv_fatbin` sections. The
`CudaFatbin` view reports entry metadata and stored ranges. Verified raw
CUBIN and PTX images are child extractions, and compressed bytes remain
available through bounded readers. See the
[CUDA fatbinary format reference](../formats/FORMAT-cuda-fatbin.md).

## HDF5 Format

HDF5 is a container of groups, datasets and attributes that are linked by address, used by Keras, hickle, Caffe and NNabla weight files. `thirdparty.pparse.lazy.hdf5` parses old-style files (everything default h5py writes) and new-style files (`libver="latest"`: version 2 object headers with checksums, link messages, dense link and attribute storage (fractal heap, version 2 B-trees), and the single-chunk, implicit, fixed-array, extensible-array and version 2 B-tree chunk indexes) into one node per object and leaves dataset bytes and chunks unloaded. The `Hdf5` view (`pparse hdf5 view PATH`) walks objects, reads attributes and datasets (gzip chunks included), and reports coverage, problems and unsupported parts. Details are in `docs/formats/FORMAT-hdf5.md`.

## ML.NET

Use `pparse mlnet view --print PATH` for ML.NET ZIP repositories, individual
Model.key components, or IDV schema streams. The view exposes ordered
column graphs, producer metadata, schemas, and lazy linear and FastTree
parameter arrays. Embedded ONNX and TensorFlow data appear as scanner
child extractions.

See [the ML.NET format reference](../formats/FORMAT-mlnet.md).

## Samsung NNC

`.nnc` names two unrelated formats. `thirdparty.pparse.lazy.nnc` parses Samsung's compiled model for the
Exynos NPU: an optional `NNC3` wrapper, an `ENNC` FlatBuffer (a TFLite fork) and the NCP program. Use
`pparse nnc summary PATH`, `pparse nnc graph PATH` or `pparse nnc view --print PATH`. The NNC view
exposes tensors, the graph, provenance and a map of every byte. NPU instructions and packed weights stay
opaque, so the original network cannot be recovered.

See [the NNC format reference](../formats/FORMAT-nnc.md).

## MPEG NNR

`thirdparty.pparse.lazy.nnr` parses the other `.nnc` format, the MPEG neural network coding bitstream
(ISO/IEC 15938-17; also `.nctm`). It lists the units with tensor names, shapes and quantization fields. Use
`pparse nnr summary PATH` or `pparse nnr view --print PATH`. In Python, `NNR().open_fpath(path)` gives
`tensors()` and `get_data_bytes(name)`, which decodes the DeepCABAC data unit holding that tensor (little-endian
int32 or float32, as stored: `weight_scaling` is not applied). The decoder is pure Python, about 200 000 values a
second. Both editions (profiles 0 and 1) and partial data units are read. A tensor marked `update` holds a change
to the parent model's values, not the values.

Most edition 2 incremental updates leave out what the receiver already has, and are named but have no values until
you supply it:

```python
view.use_shapes(shapes)          # {tensor name: shape} of the model
view.use_earlier([first, second])  # NNR views of the updates before this one
```

Earlier updates are needed only by units coded with temporal or history dependent contexts; pparse says so when
one is. Give the updates of one chain, which in a federated run may be the server's. A wrong shape or chain usually
fails to decode, but not always.

See [the NNR format reference](../formats/FORMAT-nnr.md).

## NNabla NNP and NNB

Use `pparse nnabla view --print PATH` for NNP archives, standalone text and
binary protobuf, and C Runtime NNB v2/v3 files. The view exposes
`obj.graphs()`, `obj.metadata()` and lazy tensors. For a standalone
network, canonical binary protobuf and HDF5 parameter siblings are
discovered automatically.

See [the NNabla format reference](../formats/FORMAT-nnabla.md).

## NumPy NPY and NPZ

Use `pparse numpy view --print PATH` for the NPY array header or NPZ member
tree. The NumPy view provides `obj.tensor().as_numpy()` for standalone
arrays and `obj.array_names()` and `obj.tensor("key")` for NPZ archives.
Array bytes load on demand. For object arrays, `obj.object_pickle()` opens
the embedded pickle with the static parser.

See [the NumPy format reference](../formats/FORMAT-numpy.md).

## Safetensors Format

Use `pparse safetensors view PATH` for standalone files,
`pparse safetensors header PATH` for the decoded header, and
`pparse safetensors index PATH` for sharded checkpoints. The binary parser
bounds the UTF-8 JSON header by its little-endian u64 length and validates
descriptor sizes and payload ranges. Tensor offsets are relative to the
first byte after the header.

The index parser resolves each tensor through its `weight_map` entry and
opens each named sibling shard once. A direct index open retains the
mapping, metadata and missing references when a shard is absent. A scanner
claim requires a complete set of sibling shards.

Both views load tensors on demand. Use `tensor(name).get_data_bytes()` for
exact bytes, including BF16, FP8 and packed types, and
`tensor(name).as_numpy()` where the dtype has a native conversion. The
standalone view's `coverage()` reports known, padding, opaque and total bytes.
See [the Safetensors format reference](../formats/FORMAT-safetensors.md).

## Huawei OM

`thirdparty.pparse.lazy.om` reads Ascend offline models (`IMOD`): the 256-byte
header, the partition table (u32 or u64 words, chosen by which one tiles the
file), the `ge.proto.ModelDef` graph and the task list as nested protobuf, TBE
kernels as ELF child extractions, and the device and input/output records.
`view.om.Om` gives tensors (Const weights), the graph with control edges,
metadata (ATC version, command line, SoC) and a file map. DaVinci SVP files
(`PICO`) are identified and give their op graph. See
[the OM format reference](../formats/FORMAT-om.md).

## PyTorch Zip Format

PyTorch Zip Format has a `data.pkl` file that is the index of all the tensor data. The pickle also contains python execution instruction for loading the tensor data into memory. The tensor location is determined by the pickle data, but is often stored in the `data/` folder of the pytorch zip file. Also, the `data.pkl` can be multiple pickle streams (delimited by the `STOP` instruction).

TODO: Consider the tar and other version format coverage.
TODO: Consider TorchScript python code processing:
  - AST for safety & compilation (i.e. torch.jit.script)?
  - Can we use the AST to infer a computational graph?
  - Can we use the TorchScript to get layers and activation?

### Parser Implementation

**Incomplete**

The layouts it can read (legacy streams, TorchScript, mobile, `torch.package`, `torch.export`) are in `docs/formats/FORMAT-pytorch.md`.

There are at least 2 parsers involved with parsing pytorch files:

- thirdparty.pparse.lazy.zip.Parser - Parses the outer zip file of the PyTorch file.
- thirdparty.pparse.lazy.pickle.Parser - Parses the pickle index file for the PyTorch tensors.

With built-in (safe) pparse pickle parser code, pparse can interpret the entire pickle to get all of the tensor names. Given that pparse understands the dependent calls made by the PyTorch pickle (using conventional pytorch access methods), pparse should also be able to reference and read in the tensor data each tensor entry refers too.

### Viewer Implementation

**Not Started**

The viewer for PyTorch, like other viewers, is able to list the tensor names and generate `Tensor` objects that represent a single tensor. The `Tensor` object will then be responsible for its attributes, shape, data type, data, and numpy object returns.

## Onnx Format

Onnx is a cross platform format that may include an embedded computational graph with the tensor data. It is protobuf based. The protobuf definitions are available on Github. Onnx also has a standard JSON representation. 

Note: PyTorch Onnx export requires tracing and therefore can not guarentee the full computational graph.

### Parser Implementation

The Onnx format is a protobuf based format. Its assumed that the Onnx format will start with `onnx.ModelProto` message format. The pparse Onnx parser is iterative, like the other parsers, but it requires a (compiled) protobuf descriptor file to successfully work its way through the format. The protobuf parser is instantiated in a manner that provides the `onnx.pb` file and the `onnx.ModelProto` as the starting map type when used.

TODO: Use if-utf8-decodable hueristic to guess if a LEN field is a string OR a unknown submessage.
TODO: Skip (and set as UNLOADED_VALUE) for all raw_data entries until referenced.
TODO: Support onnx external data references (required for Onnx files > 2GiB/4GiB)

### View Implementation

**Not Started**

The viewer for Onnx, like other viewers, is able to list the _named_ tensors and generate `Tensor` objects that represent a single tensor. The `Tensor` object will then be responsible for its attributes, shape, data type, data, and numpy object returns. Onnx additionally has many other TensorProto messages that are part of the embedded computational graph and are not named. These are not currently reference-able via the standard `Tensor` object API. Instead, they must be dereferenced explicitly via the Node tree produced by the parser.


## Lessons Learned

While pparse design doesn't intend to change, a lot of simplicity could be applied with additional assumptions. 

## Questions / Considerations

- Are there examples of tensors that themselves are >=2GiB?
- If we assume that all structure data will always fit entirely in memory, many shortcuts could be employed.
- What complexity does multi-level-drill-down imply?
- Can we align a Node to a GZ offset mid-compression stream without knowledge of the previous decompression?

## TFRecord

Use `pparse tfrecord view PATH` for raw records or scan GZIP and ZLIB files
to find the logical TFRecord stream. The view reports frame offsets and
checksums and opens each payload as a bounded reader. A verified TensorBoard
Event marker enables Event metadata and embedded graph discovery.
See [the TFRecord format reference](../formats/FORMAT-tfrecord.md).

## MLIR bytecode

Use `pparse mlir view PATH` for `.mlirbc` files, including StableHLO portable
artifacts. The view lists the section map and the string, dialect, attr/type
and resource tables. It also lists the tensors held in `dense`, `array`,
`dense_resource` and VHLO tensor attributes, with on-demand data. It exposes
the IR as a graph of ops, values and edges, with nested regions. IREE
`#stream.parameter.named` references are listed as missing external tensors.
Textual `.mlir` is only identified. See
[the MLIR format reference](../formats/FORMAT-mlir.md).

## TensorFlow sorted-string tables

Use `pparse tf-table view PATH` to inspect LevelDB-style blocks, binary keys,
and value ranges. The view verifies raw and Snappy blocks and can resolve
TensorFlow V1 and V2 tensors when checkpoint metadata supplies the evidence.
See [the table format reference](../formats/FORMAT-tf-table.md).

## TensorStore OCDBT

Use `pparse ocdbt view PATH` with a store directory or its `manifest.ocdbt`.
The view lists retained generations and exposes key lookup and bounded value
readers for a selected snapshot. See
[the OCDBT format reference](../formats/FORMAT-tensorstore-ocdbt.md).

## Zarr

Use `pparse zarr view PATH` with a Zarr v2 or v3 store, metadata file, or
an OCDBT-backed Zarr store. Arrays expose lazy chunk reads, shard index
ranges, and byte coverage. See [the Zarr format reference](../formats/FORMAT-zarr.md).

## Java serialization

Use `pparse java-serialization view PATH` for Java version-5 object streams.
The view exposes roots, class descriptors, handle references and primitive
array byte ranges. The optional `--collection-profile` enables the
signature-checked JDK collection layouts used in the Weka fixtures.
See [the Java serialization format reference](../formats/FORMAT-java-serialization.md).


## BigDL

Use `pparse bigdl view MODEL` to inspect a native BigDL protobuf and
`pparse bigdl graph MODEL` to export its module scopes and predecessor
edges. Use `pparse bigdl tensors --weights WEIGHT MODEL` to resolve
external storage by ID. Inline models omit `--weights`. Companion data
remains lazy and can be verified with `pparse bigdl verify-weights WEIGHT`.
See [the BigDL format reference](../formats/FORMAT-bigdl.md).

### JAX Export

Use `pparse jax-export view PATH` to inspect a serialized `jax.export.Exported`
file. The view provides function metadata, input and output signatures, and the
graph and constants from its embedded StableHLO module. A scan exposes that
module as a `module.mlirbc` child. See the
[JAX Export format reference](../formats/FORMAT-jax-export.md).

### LiteRT-LM

Use `pparse litertlm view PATH` to inspect a bundle's version, section
ranges, and metadata. A scan can inspect the TFLite, tokenizer and metadata
children. The bundle view can also resolve a TFLite tensor's external
weight data, including references to sections shared by multiple models.
See the [LiteRT-LM format reference](../formats/FORMAT-litertlm.md).

### MXNet

Use `pparse mxnet view PATH` with a checkpoint's `-symbol.json` or
`-NNNN.params`. A Symbol view pairs it with the newest recognized matching
epoch in the same directory. Opening a particular epoch directly uses that
epoch. The scanner makes the same Symbol-first pairing in directories and
ZIP model archives. The view exposes named tensors, sparse storage arrays,
MXNet version metadata, and the Symbol graph. See the
[MXNet format reference](../formats/FORMAT-mxnet.md).

### RKNN

Use `pparse rknn view PATH --save-xml model.xml` to inspect Rockchip RKNN
exports. The Python view `Rknn` provides `metadata()`, `coverage()` and
`graph()`. Compiled graphs are listed in `graph()["subgraphs"]`. Use
`tensors(graph=0)` for the first compiled graph and `tensors(graph=None)`
for the JSON wrapper. Legacy exports use JSON by default.

Each tensor's `record` distinguishes logical shape, physical shape and
stored length. `get_data_bytes()` loads the stored range on demand.
`as_numpy()` uses the physical dimensions when the byte count agrees.
Use `tasks(graph=0)` for graph-local command ranges and
`commands(task_index, graph=0)` to iterate their stored register writes.
The graph's `command_bindings` lists named tensor references with the
register offset, tensor displacement and all task indices for each command.
The RV1106 graph can also include compiled Conv `command_attributes`,
ordered `auxiliary_transfers`, and `auxiliary_bypasses` where one Reshape
task reads and writes the primary buffers directly. The graph edges come
from the serialized operator inputs and outputs. Dynamic
profiles with an explicit shared-weight declaration expose `storage_alias`.
The local empty section remains visible as `section` and `stored_nbytes`,
and the tensor's data accessor reads from the verified shared section. Inspect graph `errors` and
`unresolved` for missing producers. See the [RKNN format reference](../formats/FORMAT-rknn.md).

### TVM

Use `pparse tvm view PATH` for TVM parameter files, Graph Executor JSON,
Relax VM 0.14 bytecode, and tensor-cache manifests. The view can also
locate the legacy module blob in a Linux ELF file without loading the
library. See the [TVM format reference](../formats/FORMAT-tvm.md).

### Hickle

Use `pparse hickle view PATH` to inspect legacy and modern Hickle dumps
through HDF5. The view exposes native arrays, reference aliases, version
attributes, and the stored ranges of serialized Python payloads. See the
[Hickle format reference](../formats/FORMAT-hickle.md).

### Flux BSON

Use `pparse flux view PATH` for BSON.jl model or state files. The view
presents native arrays, shared storage references, and the ordered
connections of serialized Flux Chains. See the
[Flux format reference](../formats/FORMAT-flux.md).

### XIR, Hailo and NNEF models

Use `pparse xmodel view PATH` for XIR serial_v2 graphs. The XModel view
exposes graph edges, provenance, tensor metadata and deferred constant data.
Use `pparse hailo view PATH` for HEF binaries, HN graphs, HAR tar archives
and HAR JSON manifests. The Hailo view exposes HEF section ranges and HN
graph edges and can open the manifest's named NPZ weights.
Use `pparse nnef view PATH` for flat NNEF 1.0 graphs, tensor files and
`graph.quant`. The NNEF view also accepts a model directory or tar/tar.gz
archive and relates variables to their companion tensors and quantization.
Use `pparse onednn view PATH` for oneDNN Graph API dumps (`ONEDNN_GRAPH_DUMP`, JSON).
The file has no weights; the view exposes logical tensors, ops and derived edges,
and reports `input_ports`/`output_ports` or repeated tensor ids that disagree.
