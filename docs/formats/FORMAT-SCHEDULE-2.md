# pparse format schedule, revision 2

**Status snapshot · 2026-12-22 · updates [FORMAT-SCHEDULE.md](FORMAT-SCHEDULE.md) of 2026-12-14**

Of the 70 scheduled formats, **31 are closed**, **34 are implemented and waiting for your review**, and **5 are unfinished** (om, pytorch, tensorrt, snapml, imgdnn). Most of what remains is review and a few decisions. The largest piece of unwritten parser work is PyTorch.

## Scope and sources

This document covers 84 Beads tickets: the 73 named in the original schedule (70 formats, the planning ticket `yannt-ayu`, `yannt-cvh` and `yannt-5bv.1.4`), their 9 child tickets, and 2 directly linked tickets (`yannt-47t`, `yannt-5bv.16`). Follow-up tickets that are only mentioned in ticket notes are left out, so a closed format can still have known gaps tracked elsewhere.

Status comes from the live Beads database. "Implemented" means the ticket says so and the parser code and its tests are in the working tree. Oracle and sample results are quoted from the tickets and were not repeated for this document.

## Progress

"Original estimate" is the token figure from the first schedule, in thousands. Beads holds no actual token usage, so the estimates could not be recalibrated.

| State | Formats | Original estimate | Share |
| --- | ---: | ---: | ---: |
| Closed | 31 | 2,547 | 45% |
| Implemented, waiting for review | 34 | 2,700 | 47% |
| Unfinished | 5 | 449 | 8% |
| **Total** | **70** | **5,696** | **100%** |

| Original day | Closed | Waiting for review | Unfinished |
| ---: | ---: | ---: | --- |
| 1 | 3 | 4 | – |
| 2 | 6 | 1 | – |
| 3 | 7 | 0 | – |
| 4 | 4 | 2 | tensorrt |
| 5 | 6 | 1 | – |
| 6 | 4 | 2 | pytorch |
| 7 | 0 | 7 | – |
| 8 | 0 | 6 | snapml |
| 9 | 1 | 6 | – |
| 10 | 0 | 5 | om, imgdnn |
| **Total** | **31** | **34** | **5** |

## Decisions needed from you

| Ticket | Decision | What it unblocks |
| --- | --- | --- |
| `yannt-cvh` joblib arrays | Accept alignment gaps recorded as `padding` instead of `opaque` (criterion 6). Accept that legacy ZF files are simply not identified, or ask for a probe (criterion 11). | Closing cvh, then lasagne and sklearn |
| `yannt-5bv.1.4` HDF5 hard links | (a) keep the load-order behaviour and document it, (b) choose the holding link by a fixed rule, or (c) keep all objects in one table under the root. The ticket recommends (c), which changes the tree of every HDF5 file. | The ticket itself; no format is formally blocked by it |
| `yannt-tpl` transformers | Whether the scanner should claim a whole model directory. | Final scope of transformers |
| `yannt-1pb` imgdnn | Whether identification by magic alone is worth shipping. | Starting or dropping imgdnn |
| `yannt-fl8` cambricon | Close at the current evidence, or keep open for the vendor toolchain. | Closing cambricon |

## Remaining work

### 1. Shared checks

Do these first, because every review relies on them.

- **Fix four failing shared tests.** `test_consistency.py` (2), `test_registry_options.py` (1) and `test_scan.py` (1) fail. The `OPTIONS` table in the tests lacks 18 built-in parsers, the generated-view list lacks several formats, and `nnabla.binary` is registered without a probe or being listed as built in.
- **Run the full unit suite.** Most tickets report targeted runs only, and the project rules leave the full run to you.
- **Commit the work.** The last commit to the package is from 2026-12-17. The Day 5 to Day 10 parsers, circle, and later changes to gguf, darknet and tensorrt exist only in the working tree.
- **Check the wheel.** The dlc ticket reports that clean wheel builds omit schemas listed under the `thirdparty_pparse` package-data key. Editable installs work. This was not rechecked here.
- **Refresh stale references.** The status lines of the onnx, caffe, caffe2, executorch, armnn and acuity documents still say `identified` or `researched`. The espdl and lasagne documents still say "no sample" under test vectors.

### 2. Review and close the implemented formats

All 34 are `in_progress` in Beads. The review estimate is the original Verify figure, 613k in total. It is an upper guide, since much of that checking has been done.

| Format | Beads | Day | Review · k | Known gaps and what closing needs |
| --- | --- | ---: | ---: | --- |
| [tflite](FORMAT-tflite.md) | `yannt-43z` | 1 | 22 | Code review and full suite are the two open criteria. Metadata decoding is in `yannt-43z.1`. |
| [paddle](FORMAT-paddle.md) | `yannt-l10` | 1 | 29 | All seven phases are done, but the acceptance boxes are not ticked. Paddle Lite is in `yannt-l10.1`. |
| [weka](FORMAT-weka.md) | `yannt-h9z` | 1 | 17 | Only J48 and Instances were checked. Other learners are untested. Acceptance boxes are not ticked. |
| [dl4j](FORMAT-dl4j.md) | `yannt-8te` | 1 | 20 | No updaterState, normalizer or graph view. The current header is unconfirmed on a real file, and tensor order is inferred. |
| [sentencepiece](FORMAT-sentencepiece.md) | `yannt-wzq` | 2 | 11 | The planned 99% coverage is unreachable because the charsmap stays opaque. Accept that; boxes are not ticked. |
| [circle](FORMAT-circle.md) | `yannt-w9g` | 4 | 16 | All acceptance boxes are ticked. HUFFMAN, sparse and MX payloads stay opaque. |
| [tosa](FORMAT-tosa.md) | `yannt-71z` | 4 | 16 | File map/coverage and the v0.80 schema are open criteria, both in `yannt-71z.1`. |
| [onednn](FORMAT-onednn.md) | `yannt-brz` | 5 | 10 | All acceptance boxes are ticked. The format holds no tensor data. |
| [caffe](FORMAT-caffe.md) | `yannt-jpb` | 6 | 13 | Phase filtering and older producer files are not covered. |
| [cambricon](FORMAT-cambricon.md) | `yannt-fl8` | 6 | 17 | Both layouts parse as far as the evidence goes. Tensors and graph are blocked on Neuware/CNRT or more files. |
| [catboost](FORMAT-catboost.md) | `yannt-l9y` | 7 | 16 | Text and embedding parts stay opaque. The pickle variant is not covered. |
| [lightgbm](FORMAT-lightgbm.md) | `yannt-e69` | 7 | 12 | The pickled Booster variant is not covered. |
| [espresso](FORMAT-espresso.md) | `yannt-1bv` | 7 | 19 | Binary `pbze` needs LZFSE. Loops, branches and quantization parameters are open. |
| [barracuda](FORMAT-barracuda.md) | `yannt-kyi` | 7 | 18 | v16 is checked on a real file; v19 and v20 only on synthetic ones. |
| [ncnn](FORMAT-ncnn.md) | `yannt-c94` | 7 | 24 | 18 public pairs match exactly. BF16, lookup-table and block-quantized weights have no real sample (open criterion). |
| [openvino](FORMAT-openvino.md) | `yannt-yzn` | 7 | 20 | No real sample for TensorIterator/Loop or IR v10. Compiled blobs are out of scope. |
| [qnn](FORMAT-qnn.md) | `yannt-pok` | 7 | 20 | Converter output resolves fully. The context binary is signature plus opaque payload until a real sample arrives. |
| [coreml](FORMAT-coreml.md) | `yannt-xqj` | 8 | 24 | MIL text, `coremldata.bin`, encrypted models and neural-network weight shapes are open. |
| [flax](FORMAT-flax.md) | `yannt-1mn` | 8 | 22 | Zarr v3 and multi-host Orbax, and a real sharded export, are open. |
| [transformers](FORMAT-transformers.md) | `yannt-tpl` | 8 | 17 | The PyTorch parser cannot read `.bin` shards in the test repository; `.h5` shards are open. Directory claim needs your decision. |
| [torch](FORMAT-torch.md) | `yannt-u4c` | 8 | 23 | 14 public files parse to the end. 32-bit, big-endian, Half and tds data have no real sample (open criterion). |
| [lasagne](FORMAT-lasagne.md) | `yannt-tyo` | 8 | 14 | Cannot close before `yannt-cvh`. Merge layers have no sample, and an XML audit rule rejects object dictionary keys. |
| [dot](FORMAT-dot.md) | `yannt-bxi` | 8 | 10 | No open gap recorded. |
| [dlc](FORMAT-dlc.md) | `yannt-wqh` | 9 | 20 | v2, HTP cache records and quantization fields are open. |
| [kann](FORMAT-kann.md) | `yannt-75s` | 9 | 12 | No open gap recorded. The public zoo files carry no weight values. |
| [espdl](FORMAT-espdl.md) | `yannt-3fk` | 9 | 18 | Encrypted payloads are reported as an encrypted region, with no sample to check. |
| [mindir](FORMAT-mindir.md) | `yannt-5ef` | 9 | 16 | Encrypted MindIR and compressed tensor layouts are open. |
| [kmodel](FORMAT-kmodel.md) | `yannt-6qj` | 9 | 23 | StackVM bytecode is not decoded, so V5 and later expose no tensors or operator graph. |
| [tengine](FORMAT-tengine.md) | `yannt-app` | 9 | 19 | No open gap recorded. 14 public models checked. |
| [mnn](FORMAT-mnn.md) | `yannt-0z8` | 10 | 20 | Codebook weights are not decoded. The sidecar is checked on synthetic data only. |
| [megengine](FORMAT-megengine.md) | `yannt-p02` | 10 | 19 | The v1 graph is not decoded. Packed and v1 files are synthetic only. `.tm` pickles are out of scope. |
| [sklearn](FORMAT-sklearn.md) | `yannt-gqv` | 10 | 18 | Cannot close before `yannt-cvh`. |
| [cntk](FORMAT-cntk.md) | `yannt-upe` | 10 | 22 | v1 per-operator attributes are not decoded. The `ktnc` variant is synthetic only. |
| [uff](FORMAT-uff.md) | `yannt-e3l` | 10 | 16 | No open gap recorded. Checked on a real 21 MB binary file. |

### 3. Finish the unfinished formats

Estimates are the original evidence / build / verify figures.

| Format | Beads | Status | Estimate · k | State and next step |
| --- | --- | --- | ---: | --- |
| [pytorch](FORMAT-pytorch.md) | `yannt-7ay` | open | 42 / 73 / 28 · **143** | Not started; the older parser is unchanged. Fix stride and storage offsets, shared storages and checkpoint walks, then add new dtypes and legacy streams. Also lets transformers read `.bin` shards. |
| [om](FORMAT-om.md) | `yannt-k25` | in progress | 45 / 49 / 23 · **117** | The ticket says implementation started, but the om code in the working tree is unchanged since its last commit on 2026-12-07. Seven public samples have been found, so the evidence step can go ahead without `atc`. Then fix the partition table and embedded ModelDef bounds. |
| [tensorrt](FORMAT-tensorrt.md) | `yannt-1b9` | open | 35 / 16 / 16 · **67** | Envelope parser closed and payload parser partly done, so part of this estimate is spent. The rest is in the child tickets below. |
| [snapml](FORMAT-snapml.md) | `yannt-ib5` | open | 39 / 18 / 14 · **71** | Not started. Needs a real `.dnn` file from a Lens Studio project. |
| [imgdnn](FORMAT-imgdnn.md) | `yannt-1pb` | open | 32 / 8 / 11 · **51** | Not started. Needs the decision above and a real sample. |

### 4. Child tickets

None of these had an estimate in the original schedule, so none is given here.

| Ticket | Parent | Status | Remaining work |
| --- | --- | --- | --- |
| `yannt-43z.1` | tflite | open | Decode the M001 and CONVERSION_METADATA buffers. This also covers the metadata left out of mediapipe. |
| `yannt-l10.1` | paddle | open | Build the Paddle Lite `.nb` parser. The plan is written, and nothing in the parent blocks it. |
| `yannt-71z.1` | tosa | open | Ship the v0.80 schema, file map and coverage, and JSON form. Test a file from a real producer. |
| `yannt-1b9.1` | tensorrt | blocked | Check headers against plans built with a pinned SDK. Needs an NVIDIA GPU host with TensorRT. |
| `yannt-1b9.3` | tensorrt | in progress | 658 tensor records and 56 CUDA binaries are extracted from five public plans. Graph edges are open; the weight-stripped comparison needs the SDK host. |
| `yannt-1b9.4` | tensorrt | open | Identify builder timing caches. Needs controlled SDK samples. |

## Suggested order

1. Fix the shared tests, run the full suite and commit.
2. Decide `yannt-cvh`, then review sklearn and lasagne.
3. Review the formats with the fewest gaps: circle, onednn, dot, kann, tengine and uff. Then work through the rest of the review table.
4. Build PyTorch, then recheck the transformers `.bin` shards.
5. Finish om, using the public samples.
6. Do `yannt-71z.1` to complete tosa, then `yannt-43z.1` and `yannt-l10.1`.
7. Resolve `yannt-5bv.1.4` when the tree shape can change without disturbing the reviews.
8. Take up tensorrt children, snapml, imgdnn and further cambricon work when hardware, samples or toolchains arrive.

## Dependencies

| Ticket | Relation | State |
| --- | --- | --- |
| `yannt-cvh` | Blocks lasagne and sklearn | Implemented; waiting for the decisions above |
| `yannt-6vq` mlir | Blocked jax-export | Both closed |
| `yannt-9kz.1`, then `yannt-9kz.2` | NNR parser, then DeepCABAC decoder; children of nnc | Both closed. Profile 1 was added later; see [FORMAT-nnr.md](FORMAT-nnr.md). |
| `yannt-47t` | Related to nnc: FlatBuffers union bug | Closed |
| `yannt-1b9.2` | TensorRT envelope parser, child of tensorrt | Closed |
| `yannt-5bv.16` | Related to flax: Zarr arrays | Closed |
| `yannt-5bv.1.4` | HDF5 load order; no formal link to a format | Open; waiting for a decision |

## Completed formats

| Format | Beads | Day | Closed | Delivered scope |
| --- | --- | ---: | --- | --- |
| [gguf](FORMAT-gguf.md) | `yannt-ygr` | 1 | 2026-12-22 | Rewritten parser, split-shard claim, `tensors` and `kv` commands. The 57 tensors of a real three-shard set resolve. |
| [safetensors](FORMAT-safetensors.md) | `yannt-nln` | 1 | 2026-12-14 | Bounded header parsing, shard and index claims, coverage. All 629 tensor hashes match the reference reader. |
| [bigdl](FORMAT-bigdl.md) | `yannt-2pl` | 1 | 2026-12-14 | Protobuf module and big-endian weight companion. 16 tensor references verified on two public samples. |
| [numpy](FORMAT-numpy.md) | `yannt-x0n` | 2 | 2026-12-15 | NPY v1–v3, NPZ, and static inspection of object arrays. |
| [mlir](FORMAT-mlir.md) | `yannt-6vq` | 2 | 2026-12-15 | Bytecode v0–v6, dense and resource tensors, region graph. Properties are decoded for five operations; the rest stay raw. |
| [darknet](FORMAT-darknet.md) | `yannt-lij` | 2 | 2026-12-22 | cfg and weights pair with regions, coverage and a partial graph. You confirmed D1–D3 and D5 on 2026-12-22. |
| [keras](FORMAT-keras.md) | `yannt-nzi` | 2 | 2026-12-15 | `.keras`, legacy `.h5` and `.weights.h5`, with tensors, graph and provenance. |
| [nnabla](FORMAT-nnabla.md) | `yannt-8xu` | 2 | 2026-12-15 | NNP, NNTXT and NNB v2/v3. NNB operator arguments stay opaque. |
| [mlnet](FORMAT-mlnet.md) | `yannt-gyz` | 2 | 2026-12-15 | Archive, model headers, pipeline graph, linear and FastTree tensors. Other component bodies stay opaque. |
| [jax-export](FORMAT-jax-export.md) | `yannt-fk5` | 3 | 2026-12-16 | Exported wrapper and bounded StableHLO child, handed to the MLIR parser. |
| [litertlm](FORMAT-litertlm.md) | `yannt-6za` | 3 | 2026-12-16 | Section directory and typed children, including external TFLite weights. |
| [mxnet](FORMAT-mxnet.md) | `yannt-9a5` | 3 | 2026-12-16 | NDArray streams V1–V3, sparse arrays, Symbol graph and MAR grouping. |
| [tvm](FORMAT-tvm.md) | `yannt-dvi` | 3 | 2026-12-16 | Params, graph JSON, VM, tensor cache and the legacy ELF blob. Device-private records stay opaque. |
| [hickle](FORMAT-hickle.md) | `yannt-8un` | 3 | 2026-12-16 | Hickle v3–v5 view over HDF5. Pickle fallbacks stay opaque. |
| [flux](FORMAT-flux.md) | `yannt-72m` | 3 | 2026-12-16 | BSON.jl arrays, aliases and Chain/Dense view. |
| [rknn](FORMAT-rknn.md) | `yannt-3m0` | 3 | 2026-12-17 | Outer header, JSON trailer and sections, checked on 11 exports. Encrypted variants stay opaque. |
| [xmodel](FORMAT-xmodel.md) | `yannt-p2y` | 4 | 2026-12-17 | serial_v2 graph and tensors, matched to protoc on a full V70 sample. |
| [hailo](FORMAT-hailo.md) | `yannt-9ry` | 4 | 2026-12-17 | HEF v0–v3 framing, HN and plain-tar HAR. All 73 HAR array hashes match. |
| [nnef](FORMAT-nnef.md) | `yannt-b0e` | 4 | 2026-12-17 | Flat NNEF 1.0 graph, quantization and `.dat` tensors. 106 tensors match on the public MobileNet. |
| [nnc](FORMAT-nnc.md) | `yannt-9kz` | 4 | 2026-12-17 | Samsung ENNC/NNC3 here; MPEG NNR in the two closed child tickets. |
| [onnx](FORMAT-onnx.md) | `yannt-zjv` | 5 | 2026-12-18 | IR 14 schema, typed, packed and string tensors, external data, nested graphs and functions. |
| [tf](FORMAT-tf.md) | `yannt-bgf` | 5 | 2026-12-22 | GraphDef, MetaGraphDef, SavedModel and variables, matched to TensorFlow 2.22.1. |
| [caffe2](FORMAT-caffe2.md) | `yannt-az0` | 5 | 2026-12-18 | Predict/init pairing and fill tensors, matched to the official reader on SqueezeNet. |
| [executorch](FORMAT-executorch.md) | `yannt-6zu` | 5 | 2026-12-18 | ET12 program, constant segments and bounded delegates. Mutable and external tensors are not covered. |
| [armnn](FORMAT-armnn.md) | `yannt-dq9` | 5 | 2026-12-18 | ARMN graph and constants, checked on a generated fixture only. |
| [acuity](FORMAT-acuity.md) | `yannt-dbh` | 5 | 2026-12-18 | JSON graph on all 78 public zoo files. `.data` and `.quantize` are inventoried, not decoded. |
| [mediapipe](FORMAT-mediapipe.md) | `yannt-yr5` | 6 | 2026-12-22 | `.task` bundles and calculator graphs, checked on 215 official text graphs. |
| [mslite](FORMAT-mslite.md) | `yannt-9vm` | 6 | 2026-12-22 | MSL0–MSL2 schemas; one public model is 100% mapped. MSL1 and MSL2 files from the real converter are unchecked, and packed weights stay opaque. |
| [tnn](FORMAT-tnn.md) | `yannt-4nf` | 6 | 2026-12-22 | Paired proto and model reader, checked with TNN's own loader and packer. |
| [xgboost](FORMAT-xgboost.md) | `yannt-34x` | 6 | 2026-12-22 | JSON, UBJSON and legacy binary, matched to XGBoost 1.7.6, 2.0.3 and 3.5.0. |
| [vnnmodel](FORMAT-vnnmodel.md) | `yannt-dfh` | 9 | 2026-12-22 | 15 public files (36 networks) fully mapped. Weight axis order is inferred; no reference reader exists. |

The planning ticket `yannt-ayu` closed on 2026-12-14 with the original schedule.

## Test evidence for this snapshot

On 2026-12-22, the 75 test files for the scheduled formats, joblib, Zarr and the shared registry gave **1,711 passed, 4 failed and 94 skipped**. The failures are the four shared tests listed above. Many of the skips need sample files that are not in the repository. The shared load-order, load-limit, XML and audit suites were not run, and neither was the full suite.
