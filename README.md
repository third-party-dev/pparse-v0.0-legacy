# pparse

This directory contains the pparse implementation. Install its Python package in a virtual environment separate from the existing pparse distribution.

- `spec/` holds specifications, CDDL and shared test vectors.
- `c/include/` holds the C interface.
- `rust/` holds the Cargo workspace, with `plugins/` and `codecs/` for future crates.
- `python/thirdparty/pparse/` holds the Python host and SDK.
- `fixtures/` holds small fixtures and their generators.
- `docs/` holds [reading-models.md](docs/reading-models.md) (tensors, weights and graphs of each format, with examples) and
  `docs/processes/` (how to extend the [TensorRT tag tables](docs/processes/tensorrt-tags.md), what a [TensorRT plan](docs/processes/tensorrt-plans.md) says of its weights, and the
  [RKNN layouts](docs/processes/rknn-layouts.md)).
- `web/` holds the browser embedder and demo.

Run these from the repository root (the checked-in runner uses Python,
PyYAML and Jinja2):

- `./packages/ppnxt/do pparse-build` and `./packages/ppnxt/do pparse-test`: the Cargo workspace;
- `./packages/ppnxt/do pparse-validate`: CDDL validation of every spec example (container, see `spec/README.md`);
- `./packages/ppnxt/do pparse-wasm-profile`: the WASM profile check (container, see `spec/wasm-profile.md`).

## Building and testing

```sh
just pparse-test         # fast: build (native + wasm), Rust tests, bundle check, Python tests (about 1-2 minutes warm)
just pparse-test-full    # adds the truncation sweeps, two-host runs, XML, replay (some minutes)
python3 packages/ppnxt/tools/quick.py zip nnr   # only these plugins: build, their tests, sweeps and fuzzing (under a minute)
just ppnxt-bundles       # regenerate bundles/*.pparse-bundle from schemas/ (needs flatc)
just ppnxt-fuzz inflate 60
```

While working on a parser, `tools/quick.py NAME` is enough; without a name it takes the plugins that changed since their tests passed, and
`host` stands for the tests of the hosts. Run all tests when the work is done. A new plugin or profile whose name is not that of its tests has to be in the lists at the top of it.

The first two are `packages/ppnxt/tools/test.sh [--full]`. Requirements: cargo (offline vendored crates), the
`wasm32v1-none` target (`rustup target add wasm32v1-none`), python3, `xmllint` (schema checks; skipped without
it), nightly cargo-fuzz for the fuzz targets. wasmtime-py is optional: without it the Python host skips WASM
plugins (the Rust host runs them with wasmi). Python tests load the *release* plugins, so rebuild them
(`cargo build --release`, and the wasm build in `tools/test.sh`) after changing a plugin; stale `.so` files
give confusing failures. Do not run two test runs at once: they rebuild and overwrite the same libraries.

A format built on another one is recognised by its own look at the file (`pytorch` over `zip`,
`keras` over `zip`, `hdf5` and `json`, `safetensors_index` over `json`: spec/identification.md, "The probe step"); `--parser NAME` overrides the choice.

`pparse get UNIPATH` opens one object and loads only what the path goes through (`spec/unipath.md`):

```sh
pparse get 'weights.tar.gz#dat+gzip:/#ns+tar:/model.safetensors#ns+safetensors:/a'          # its tree
pparse get 'model.safetensors.index.json#ns+safetensors-index:/b' --bytes > b.bin           # from its shard
pparse get 'llama.gguf#ns+gguf:/blk.0.attn_q.weight'                                         # tensor, metadata
pparse get 'llama.gguf#ns+gguf:/tokenizer.ggml.tokens'
pparse get 'arrays.npz#ns+npz:/a.npy#ns+numpy:/data' --bytes > a.raw                        # one array
pparse get 'model.onnx#ns+onnx:/fc1.weight' --bytes > w.bin                                  # also from external data
pparse get 'model.tflite#ns+tflite:/serving_default_input:0'                                # a tensor of any subgraph
pparse get 'model.keras#ns+keras:/dense/0'                                                   # by layer; the next is by HDF5 path
pparse get 'model.h5#ns+hdf5:/model_weights/dense'
pparse get 'model.safetensors#ns+safetensors:/a' --id                                          # UUIDs: path, data, node (spec/identity.md)
```

In Python: `Resolver(driver, open_file).get(path)` in `thirdparty/pparse/unipath.py`.

Formats that are only a schema are profiles in `tools/bundles/make_bundles.py`: `onnx`, `paddle`, `sentencepiece`, `tf-graph`, `tf-meta-graph`, `tf-saved-model`, `tf-event`,
`tf-example`, `tf-sequence-example`, `tf-object-graph`, `caffe`, `caffe2`, `coreml` (protobuf, as text too); `tflite`, `circle`, `circle-training`, `armnn`, `kann`, `mnn`, `tosa`, `tosa-v0`, `jax-export`, `executorch`, `flat-tensor` (its `.ptd` files),
`mslite` (`mslite-1`, `mslite-0` for its older versions) and the parts of a DLC, `dlc-v3-model`, `dlc-v3-params`, `dlc-v4-model`, `dlc-v4-params`, `dlc-v4-params64` (FlatBuffers); `megengine-graph` and `megengine-pack`, which are in `.mge` files; `mindir`, `cntk-v2`, `uff` (as text too) and `mediapipe-graph` are protobuf too, and
`mediapipe-geometry` and `mediapipe-manifest`, which have nothing to know them by: name them in a path.
Profiles of other parsers are formats that are JSON or XML: `mlpackage`, `transformers`, `mxnet-symbol` (`json`), `openvino` (`xml`). They give the same tree under a name of their own.

Protobuf as text is read without a schema or with one. A string over 1 MiB has a place in the file but no value. The text form of ONNX is not read. XML has to be UTF-8; entities that the document declares are not expanded, and
nothing outside the file is fetched. Containers of others:

```sh
pparse get 'saved_model.pb#ns+tf-saved-model:/meta_graphs/0/graph_def/node/0'
pparse get 'data.tfrecord#ns+tfrecord:/0#ns+tf-example:/features'                            # what a record is, the file does not say
pparse get 'events.out.tfevents.1.host#ns+tfrecord:/1/graph_def#ns+tf-graph:/node/0'        # TensorBoard
pparse get 'model.pdiparams#ns+paddle-params:/0'                                         # tensors have no names there: a number
pparse get 'gemma.litertlm#ns+litertlm:/000-TFLiteModel.tflite#ns+tflite:/version'
pparse get 'Model.mlpackage/Data/com.apple.CoreML/weights/weight.bin#ns+mil-blob:/64' --bytes   # weights of Core ML, by the place that the program says
pparse get 'net.param#ns+ncnn:/conv1'                                                        # a layer; the next two are tensors
pparse get 'net.tnnmodel#ns+tnn:/conv1.filter'
pparse get 'net.tmfile#ns+tengine:/fc'
pparse get 'net-0010.params#ns+mxnet:/arg:conv0_weight' --bytes                              # MXNet, Barracuda, NNEF
pparse get 'net.nn#ns+barracuda:/weights' --bytes
pparse get 'w.dat#ns+nnef:/tensor' --bytes
pparse get 'net.t7#ns+torch7:/modules.1.weight'                                              # Lua Torch, by the way to an object; then CNTK, and a layer of Darknet
pparse get 'net.dnn#ns+cntk:/W'
pparse get 'net.cfg#ns+darknet:/0'
pparse get 'net.mge#ns+megengine:/model#ns+megengine-graph:/oprs/0'                          # MegEngine
pparse get 'net.dlc#ns+zip:/model#ns+dlc:/data'                                              # Qualcomm; the next is a bundle of MediaPipe
pparse get 'hand.task#ns+zip:/detector.tflite#ns+tflite:/'
pparse get 'net.bin#ns+bytes:'                                                             # a file of no format: only how long it is
pparse get 'export.jax#ns+jax-export:/mlir_module_serialized#ns+mlir:/'                      # the module in an export of JAX
pparse get 'model.bson#ns+bson:/model/layers'                                                 # trees without a schema: BSON, UBJSON and FlexBuffers
pparse get 'model.ubj#ns+ubjson:/learner/objective'
pparse get 'net.flexbuffers#ns+flexbuffers:/layers'                                          # nothing says that it is one, so a path has to
pparse get 'libmodel.so#ns+elf:/__tvm_params__data_ndarray' --bytes                          # what a symbol stands for; so in PE and Mach-O
pparse get 'model.dll#ns+pe:/__tvm_dev_mblob' --bytes
pparse get 'libmodel.dylib#ns+macho:/arm64#ns+macho:/___tvm_dev_mblob' --bytes               # in a file for several processors
pparse get 'libmodel.so#ns+elf:/.nv_fatbin#ns+cuda_fatbin:/2-80'                             # code for a GPU: its kind and where it is
```

```sh
pparse get 'legacy.params#ns+tvm:/p0' --bytes                                                # TVM; the next is the same in a compiled library
pparse get 'legacy.so#ns+elf:/__tvm_dev_mblob#ns+tvm:/p0' --bytes
pparse get 'net.joblib#ns+pickle:/1/layers_'                                                 # what joblib and pickle write; nothing of it is run
```

A source can be a URL: `pparse parse http://host/model.safetensors` and `pparse get 'http://host/m.h5#ns+hdf5:/w'` read only the byte
ranges they need (HTTP `Range`), and files beside it (HDF5 external pieces, shards) come from the same server. The Python host reads
`http:` and `https:`; the Rust host reads `http:` only (it has no TLS) and says so for `https:`.

**pparse in a browser.** `rust/pparse-web` is the host core (store, driver, scanner) compiled to `wasm32v1-none`, 412 KiB. The
embedder supplies its platform layer through imports: the bytes of the source, and the plugins. `web/pparse.mjs` is that embedder
in JavaScript. It runs each WASM plugin context as a fresh instance, as the native host does, but without fuel. To try it:
1. `web/build.sh OUT` builds the host and the json and safetensors plugins and copies the demo next to them.
2. `python3 -m http.server -d OUT` serves the folder.
3. Open `demo.html` and pick a file. It is parsed in a Worker and nothing is uploaded.

Run by node, the same code gives a binary dump byte for byte equal to the native host's (`python/tests/test_web.py`). Only the
file source is supported so far: derived sources (codecs) and bundle profiles are not wired in.

**Plugins linked into the host.** Native plugins can be linked into the binary, which then finds them with no `--plugins`
(plan 8.8). `rust/tools/static/link.sh OUT json safetensors` builds each plugin as a static library, partially links it into
`OUT/<id>.o`, and leaves `pparse_plugin_v1_<id>` as its only global symbol, so plugins cannot collide whatever language they are
written in. Each COMDAT group gets a signature of its own. Then build:

    PPARSE_STATIC=OUT/json.o:OUT/safetensors.o cargo build --release -p pparse-host --features static-plugins

- **How the host finds them.** pparse-sdk puts a pointer to each plugin's entry in the section `pparse_plugins`, and the host walks it
  between `__start_pparse_plugins` and `__stop_pparse_plugins`.
- **Precedence.** A plugin in a `--plugins` directory takes the place of a linked one with the same id.
- **Platforms.** ELF only so far (yannt-3ib8).

**Plugins from a remote store.** `--remote URL` (repeatable) adds a store on a web server, such as an S3 bucket with public
objects. Its root has `pparse-index.txt`, one line per file: `<sha256> <size> <path>`. Write it with
`python3 -m thirdparty.pparse.remote DIR > DIR/pparse-index.txt`.
- **Caching.** Each scan fetches the index and only the files whose hash the cache (`--remote-cache DIR`, default
  `~/.cache/pparse/remote`) does not hold. It verifies each file against its hash, and searches the mirror after the directories.
- **Trust.** A store is untrusted: only its WASM plugins and bundles are used, and native libraries and RPC descriptors are skipped
  with the reason. `--remote-trusted URL` marks a store trusted. A TLS certificate does not make the files trusted, and
  neither do signatures (next).
- **Protocols.** The Rust host reads `http:` stores only, and the server must serve byte ranges. The Python host reads `https:` too.

**Signed plugins.** A signature is a file `<name>.sig` beside a plugin, bundle or RPC descriptor, made with OpenSSH:

    ssh-keygen -Y sign -n pparse-plugin -f KEY json.wasm            # writes json.wasm.sig
    echo "me@example.org $(cat KEY.pub)" > trusted                  # who may sign: allowed_signers, see ssh-keygen(1)
    pparse parse FILE --plugins DIR --signers trusted

- **Keys for each source.** `--signers FILE` is about the `--plugins` or `--remote` before it. Before any of them, it is about every
  source without keys of its own.
- **What is refused.** A file whose signature is not good is skipped with the reason, before anything of it runs. A file without a
  signature is still used, so someone who can change the folder can take the signature away: `--require-signatures` refuses
  those too.
- **What is covered.** The files of a bundle, through the digests in it. The program of an RPC descriptor needs a signature of its own if
  the descriptor gives a path to it; files that its arguments name are not checked.
- **Without a network.** A remote store with keys is used from the cache if its index cannot be fetched. Every file then needs a good
  signature. Put the `.sig` files into the store before writing its index.
- **Trust stays as it is.** Native and RPC plugins of a store still need `--remote-trusted`.
- **Who verifies.** The Rust host runs `ssh-keygen` (OpenSSH 8.2 or later; the cargo feature `plugin-signatures`, on by default; without
  it the host has no such code). The Python host uses the package `cryptography` for plain Ed25519 keys if it is installed, else
  `ssh-keygen`. Without either, signed files of a source with keys are refused as not checkable.

**Plugins built into the host.** `PPARSE_EMBED=DIR cargo build --release -p pparse-host` builds every `.wasm` plugin, schema bundle and
bundle data file under DIR into the binary. It then needs no `--plugins` (`pparse plugins` lists them), and a plugin in a directory given
with `--plugins` takes the place of an embedded one with the same id. Native and RPC plugins cannot be embedded. The Python host does
the same with the files of the package folder `thirdparty/pparse/embedded`. Embedded bundles are verified against their digests like
files.

`pparse scan DIR` identifies and loads every file under a directory, a store per file, and prints a line for each: path,
parser, state, nodes, bytes the store holds, depth reached. `--jobs N` scans N files at once; the lines do not change. With
`--memory-cap BYTES` each file is parsed a level deeper at a time, afresh, and the deepest level whose store stays within the cap is
kept (`capped`). A format whose root alone holds more (the header of a safetensors file, a pickle) is reported `over the cap at its
root`. The last line gives the largest store kept, the files over the cap and the peak RSS. Two sparse safetensors files of 3 and
5 GiB scan in 0.3 s and 37 MiB of RSS, since only their headers are read. The Python host has the command too, with
`-` for the bytes that a store holds and without `--memory-cap`.

DOT (`dot`), Espresso (`espresso`), NNabla's `.nnb` (`nnb`), the weights of BigDL (`bigdl_weights`) and arrays of Deeplearning4j (`nd4j`) have parsers of their own. `nnabla` and `bigdl` are profiles of `protobuf`; `onednn`, `tvm-graph`,
`tvm-cache`, `espresso-net`, `espresso-shape` and `orbax` are profiles of `json`.

```sh
pparse get 'model.rknn#ns+rknn:/payload'                                                     # Rockchip; what the compiler made is a flatbuffer in most files
pparse get 'model.om#ns+om:/WEIGHTS_DATA' --bytes                                            # Ascend; MODEL_DEF and TASK_INFO are messages
pparse get 'model.kmodel#ns+kmodel:/0'                                                       # Kendryte: a layer, or a module from version 5 on
```

Models for chips: `rknn`, `kmodel`, `espdl` (ESP-DL), `hef` (Hailo), `qnn` (Qualcomm's context binaries), `samsung_nnc` and `om` (Ascend) have parsers of their own. `xmodel` is a profile of `protobuf`, `ennc` (Samsung) one of
`flatbuffers`; `acuity`, `qnn-net`, `hailo-hn` and `hailo-manifest` are profiles of `json`. The code for a chip is listed, not decoded.

TensorRT plans (`tensorrt`): the envelope (the JSON of Ultralytics, the directory and sections of `ftrt`, the PE image in `NAEL`), the tensor table and bundles of GPU code in `NGNE`, and the tagged stream that has the
layers, as a tree. Nothing needs a GPU; what the layers compute and the weights in `THGW` are not decoded.

Cambricon's offline models (`cambricon`), both layouts: functions, kernels and the tensors they take and give in the binary one (`\x7fMEF`), the segments of data and code in the older text one. The code of a kernel is not decoded.

SnapML (`.dnn` of Lens Studio) is the profile `snapml` of `protobuf`, with a schema written from three public models: Snap has published none.

The models of JOYY's VNN SDK (`vnnmodel`) are read front to back: the networks with their layers and half float weights, then the kernel that runs each layer on each of eight targets. There is no specification; the layout was read off the public models.

The IR files of Imagination's IMGDNN (`imgdnn`) are a header of 13 bytes in front of NNVM's JSON of a graph or TVM's parameters, which `json` and `tvm` read. Nothing says how long the body is: it is the rest of the file, so a cut file is known only by its body being cut. The header is what the SDK's reader checks; no file of Imagination's has been seen.

The binary models of XGBoost before 3.1 (`xgboost`, with or without `binf`) are the learner's parameters, the objective and the booster, then the booster's parameters and records: a `tree` of gbtree and dart with its parameters, nodes and statistics, or gblinear's `tensor` of weights; then the group of each tree (and a dart booster's weights of its trees) and the attributes. The nodes are 20 bytes and the statistics 16 each, which the parser gives as places and counts, not as records. XGBoost's JSON and UBJSON are read by `json` and `ubjson`; a base64 model is refused, as XGBoost has refused it since 1.0, and a text dump is not a model.

The native models of CatBoost (`catboost`, `.cbm`) are `CBM1`, the size of the core, the core as FlatBuffers (`TModelCore`, which `flatbuffers` reads with the profile `catboost-core`), and the parts that the core's `ModelPartIds` names. The parser reads that list from the core itself, as it has to know whether the CTR tables follow: their count, and each table as a sized FlatBuffers buffer (`catboost-ctr`). The parts after them, the processing of texts and embeddings, have no known layout and are left as the bytes after the model. The schemas are CatBoost's own (Apache-2.0), in `tools/bundles/schemas/catboost`.

The model files of ML.NET are ZIP archives that `zip` reads; `mlnet` reads their streams. A `Model.key` is a header of 256 bytes, the component's body, a table of UTF-16 strings and the name of the assembly, then `LEDOM\0LM`: the body is given as far as the component's layout is known (the transformer chain, the column transforms, n-grams, the pipe of a loader and its transforms, ONNX, term maps, normalizers, image transforms, linear, multiclass and prediction components, and the tree ensembles of FastTree and FastForest, tree by tree), with its numbers as tensors and the rest as `opaque` bytes. A data view (`.idv`, `Schema`) is read down to each column's codec, its blocks and its metadata, whose values are not decoded yet. The side streams `OnnxModel` and `TFModel` have no magic: the probe takes them by their names, and the step, which has no name, tells ONNX from a GraphDef by the model's first field.

Object streams of Java (`java`) have the classes first, then what was written; data that a class wrote itself is under `$CLASS`. What an export of a PE or Mach-O file stands for has no length there: it goes up to the end of
the section. Compressed GPU code is listed but not unpacked.

XML: `pparse parse FILE --dump xml [--fidelity index|values|resume]`, `pparse xml DUMP.bin` and
`pparse xml DOC.xml` on both hosts; schema `spec/pparse-2.xsd`, generated from the CDDL by
`python3 tools/xsd/make_xsd.py`.

## Plugin backends: throughput

`tools/bench/backends.py` runs the same parses with the plugins built as native libraries and as WASM modules. It checks that every
backend gives the same output, byte for byte, and reports the median of 5 runs of the release host (yannt-ewzu). The inputs come from
`--make`:
- **json**: `parse` of 19.7 MB of JSON;
- **safetensors**: `parse` of a header of 20,000 tensors;
- **deflate**: `get FILE#dat+gzip:/ --bytes` of 48 MiB gzipped to 22.4 MB.

Machine: AMD Ryzen AI 9 HX 370 (24 threads), Linux, otherwise idle, 2026-12-25.

| case | input | native s | native MB/s | wasmi s | wasmi MB/s | wasmi / native |
|---|---:|---:|---:|---:|---:|---:|
| json | 19.7 MB | 4.667 | 4.2 | 22.257 | 0.9 | 4.8× |
| safetensors | 3.0 MB | 0.808 | 3.8 | 3.831 | 0.8 | 4.7× |
| deflate | 22.4 MB | 2.007 | 11.1 | 46.663 | 0.5 | 23× |

- **What the times include.** They cover the whole host (store, dump) as well as the plugin. The parsers lose about 5× in wasmi, an
  interpreter. A codec loses about 23×, since nearly all of its time is in the plugin's inner loop.
- **Recommendation for now:**
  - native plugins where they are trusted, which is the default for the bundled ones;
  - wasmi for plugins that are not trusted;
  - codecs native whenever possible.
- **wasmtime (runtime with Pulley or precompiled native code, and the JIT; yannt-m031) is not measured yet.** Its crates are not in
  the offline cargo cache, and adding them is a dependency the user has to approve. Its rows will be added here when it is built.

## Codecs and archives

| Files | Parser | Codecs |
| --- | --- | --- |
| `.gz .tgz`, `.sz .zst .bz2 .lz4 .xz .zlib .lzma` | `gzip`, `stream` | `deflate snappy zstd bzip2 lz4 lzma` |
| `.zip .tar .7z .rar` | `zip tar sevenzip rar` | the same, and `ppmd unrar` |
| `.nnc` (MPEG NNR) | `nnr` | `deepcabac` |

Members of zip files can also be packed with bzip2, LZMA, zstd and xz. Not supported, and listed with an error: encrypted files, files split over volumes, BCJ2 and Deflate64 in 7z, the packing of RAR 7 and
of RAR before 2.9. Every codec passes the tests of `python/tests/test_codecs.py`: what it decodes against another tool, in small steps,
from saved state, cut at every byte, and damaged. `python3 tools/fuzz_codecs.py` damages more of them at random (needs the debug build).

Each plugin as WASM (`python3 tools/wasm_sizes.py` after the release build):

<!-- wasm sizes: tools/wasm_sizes.py -->
| Plugin | Kind | KB | KB with gzip |
| --- | --- | --- | --- |
| bzip2 | codec | 78 | 31 |
| deepcabac | codec | 96 | 38 |
| deflate | codec | 59 | 23 |
| lz4 | codec | 75 | 30 |
| lzma | codec | 107 | 45 |
| ppmd | codec | 85 | 34 |
| snappy | codec | 73 | 30 |
| unrar | codec | 116 | 47 |
| zstd | codec | 93 | 38 |
| barracuda | parser | 109 | 40 |
| bigdl_weights | parser | 94 | 35 |
| bson | parser | 106 | 40 |
| bytes | parser | 85 | 32 |
| cambricon | parser | 112 | 42 |
| catboost | parser | 96 | 36 |
| cntk | parser | 106 | 40 |
| cuda_fatbin | parser | 95 | 35 |
| darknet | parser | 101 | 38 |
| dlc | parser | 92 | 34 |
| dot | parser | 109 | 41 |
| elf | parser | 115 | 44 |
| espdl | parser | 95 | 36 |
| espresso | parser | 94 | 35 |
| flatbuffers | parser | 139 | 53 |
| flexbuffers | parser | 104 | 40 |
| gguf | parser | 109 | 42 |
| gzip | parser | 80 | 31 |
| hdf5 | parser | 291 | 103 |
| hef | parser | 93 | 35 |
| imgdnn | parser | 92 | 34 |
| java | parser | 120 | 45 |
| json | parser | 110 | 51 |
| keras | parser | 193 | 64 |
| kmodel | parser | 109 | 40 |
| latin1 | parser | 89 | 33 |
| lightgbm | parser | 130 | 56 |
| litertlm | parser | 103 | 39 |
| macho | parser | 115 | 43 |
| megengine | parser | 93 | 35 |
| mil_blob | parser | 94 | 35 |
| mlir | parser | 181 | 67 |
| mlnet | parser | 228 | 78 |
| msgpack | parser | 114 | 43 |
| mxnet | parser | 101 | 37 |
| ncnn | parser | 126 | 55 |
| nd4j | parser | 97 | 36 |
| nnb | parser | 120 | 45 |
| nnef | parser | 146 | 62 |
| nnr | parser | 181 | 65 |
| numpy | parser | 92 | 37 |
| ocdbt | parser | 114 | 42 |
| om | parser | 115 | 44 |
| paddle_lite | parser | 100 | 37 |
| paddle_params | parser | 96 | 36 |
| pe | parser | 106 | 40 |
| pickle | parser | 144 | 61 |
| protobuf | parser | 187 | 80 |
| pytorch | parser | 124 | 47 |
| qnn | parser | 93 | 34 |
| rar | parser | 117 | 45 |
| rknn | parser | 98 | 37 |
| safetensors | parser | 97 | 37 |
| safetensors_index | parser | 78 | 29 |
| samsung_nnc | parser | 104 | 39 |
| sevenzip | parser | 127 | 49 |
| stream | parser | 87 | 34 |
| tar | parser | 94 | 35 |
| tengine | parser | 117 | 44 |
| tensorrt | parser | 139 | 53 |
| tf_table | parser | 116 | 44 |
| tfrecord | parser | 97 | 37 |
| tnn | parser | 113 | 42 |
| torch7 | parser | 153 | 63 |
| tvm | parser | 116 | 42 |
| ubjson | parser | 106 | 40 |
| vnnmodel | parser | 125 | 45 |
| xgboost | parser | 101 | 37 |
| xml | parser | 87 | 34 |
| zarr | parser | 139 | 61 |
| zip | parser | 91 | 35 |
<!-- end -->
