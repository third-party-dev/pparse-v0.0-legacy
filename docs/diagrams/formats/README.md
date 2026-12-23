# Format layout diagrams

One picture per format pparse reads: what the bytes of a file of that format hold, from start to end, in plain words.
Each picture is a standalone SVG (Inkscape-friendly, no CSS, no external files) made by a short script.

## How to read them

- A file is drawn as a horizontal strip, start on the left. Widths are **not to scale**: a 4-byte signature and a
  4 GB block of weights get room to be read, not their true share.
- A gray funnel under a region opens it up: the strip below is what that region holds.
  A lettered disc (A, B, ...) does the same when the opened region is not in the strip just above.
- Regions too narrow for their words get a numbered disc; the key under the picture names them.
- Curved arrows mean "points to" (an offset or a reference).
- Offsets on a ruler are byte positions. Where a caption says so, they come from one sample file; otherwise they are
  fixed by the format.
- Colors always come with a second cue (dots, hatching, dashes or an icon) and a legend:

| Color | Meaning |
| --- | --- |
| darker blue | signature (magic bytes) |
| light blue | header: fixed fields |
| purple, dotted | table of contents, offsets, directory |
| teal | description: graph, names, settings |
| green | weights and other bulk values |
| orange, gear icon | compressed (decoded on demand) |
| brown | compiled machine code |
| white, envelope icon | a complete file inside |
| gray, dashed | padding or unused space |
| gray, hatched | not decoded (kept as raw bytes) |
| white, dotted | more of the same |

In a dark-mode notebook, put the SVG on a white panel: `IPython.display.SVG("docs/diagrams/formats/gguf.svg")`.

## Regenerating

```bash
cd packages/thirdparty_pparse/docs/diagrams/formats
for f in fmt_*.py; do python3 "$f"; done     # not python3 -I: the kit is found through layout.py
```

`layout.py` turns a short description (regions, zooms, links) into the picture; colors and shapes come from
`scripts/diagrams/kit.py` (`LAYOUT_STYLE`). Do not regenerate over an SVG someone has edited by hand in Inkscape.

## The diagrams

101 diagrams. The source column names where the layout was taken from.

| SVG | Format | Script | Source |
| --- | --- | --- | --- |
| [acuity](acuity.svg) | Acuity network description (.json) | `fmt_acuity.py` | [FORMAT-acuity](../../formats/FORMAT-acuity.md) |
| [armnn](armnn.svg) | Arm NN model (.armnn) | `fmt_armnn.py` | [FORMAT-armnn](../../formats/FORMAT-armnn.md) |
| [barracuda](barracuda.svg) | Unity Barracuda model (.nn) | `fmt_barracuda.py` | [FORMAT-barracuda](../../formats/FORMAT-barracuda.md) |
| [bigdl](bigdl.svg) | BigDL model (.model, .bigdl) | `fmt_bigdl.py` | [FORMAT-bigdl](../../formats/FORMAT-bigdl.md) |
| [bson](bson.svg) | BSON documents (.bson) | `fmt_bson.py` | [FORMAT-bson](../../formats/FORMAT-bson.md) |
| [bzip2](bzip2.svg) | bzip2 file (.bz2) | `fmt_bzip2.py` | parser code, public spec |
| [caffe](caffe.svg) | Caffe weights (.caffemodel) and network (.prototxt) | `fmt_caffe.py` | [FORMAT-caffe](../../formats/FORMAT-caffe.md) |
| [caffe2](caffe2.svg) | Caffe2 model (predict_net.pb + init_net.pb) | `fmt_caffe2.py` | [FORMAT-caffe2](../../formats/FORMAT-caffe2.md) |
| [cambricon](cambricon.svg) | Cambricon offline model (.cambricon) | `fmt_cambricon.py` | [FORMAT-cambricon](../../formats/FORMAT-cambricon.md) |
| [catboost](catboost.svg) | CatBoost model (.cbm) | `fmt_catboost.py` | [FORMAT-catboost](../../formats/FORMAT-catboost.md) |
| [circle](circle.svg) | Circle model (.circle) | `fmt_circle.py` | [FORMAT-circle](../../formats/FORMAT-circle.md) |
| [cntk](cntk.svg) | CNTK model (.model, .dnn) | `fmt_cntk.py` | [FORMAT-cntk](../../formats/FORMAT-cntk.md) |
| [compression-streams](compression-streams.svg) | Bare compression streams (.z, .lzma, .lz4) | `fmt_compression-streams.py` | [FORMAT-compression-streams](../../formats/FORMAT-compression-streams.md) |
| [coreml](coreml.svg) | Core ML package (.mlpackage) | `fmt_coreml.py` | [FORMAT-coreml](../../formats/FORMAT-coreml.md) |
| [cuda-fatbin](cuda-fatbin.svg) | CUDA fatbinary (.fatbin) | `fmt_cuda-fatbin.py` | [FORMAT-cuda-fatbin](../../formats/FORMAT-cuda-fatbin.md) |
| [darknet](darknet.svg) | Darknet model (.cfg + .weights) | `fmt_darknet.py` | [FORMAT-darknet](../../formats/FORMAT-darknet.md) |
| [dl4j](dl4j.svg) | Deeplearning4j model (.zip) | `fmt_dl4j.py` | [FORMAT-dl4j](../../formats/FORMAT-dl4j.md) |
| [dlc](dlc.svg) | Qualcomm SNPE / QNN container (.dlc) | `fmt_dlc.py` | [FORMAT-dlc](../../formats/FORMAT-dlc.md) |
| [dot](dot.svg) | Graphviz graph (.dot, .gv) | `fmt_dot.py` | [FORMAT-dot](../../formats/FORMAT-dot.md) |
| [elf](elf.svg) | ELF executable or shared library (.so, .o, executable) | `fmt_elf.py` | [FORMAT-elf](../../formats/FORMAT-elf.md) |
| [espdl](espdl.svg) | ESP-DL model (.espdl) | `fmt_espdl.py` | [FORMAT-espdl](../../formats/FORMAT-espdl.md) |
| [espresso](espresso.svg) | Apple Espresso model (.espresso.net, .shape, .weights) | `fmt_espresso.py` | [FORMAT-espresso](../../formats/FORMAT-espresso.md) |
| [executorch](executorch.svg) | ExecuTorch program (.pte) | `fmt_executorch.py` | [FORMAT-executorch](../../formats/FORMAT-executorch.md) |
| [flatbuffers](flatbuffers.svg) | FlatBuffers buffer (TFLite, Circle, MNN, ...) | `fmt_flatbuffers.py` | parser code, public spec |
| [flax](flax.svg) | Flax checkpoint (flax_model.msgpack) | `fmt_flax.py` | [FORMAT-flax](../../formats/FORMAT-flax.md) |
| [flexbuffers](flexbuffers.svg) | FlexBuffers value (schema-less FlatBuffers) | `fmt_flexbuffers.py` | [FORMAT-flexbuffers](../../formats/FORMAT-flexbuffers.md) |
| [flux](flux.svg) | Flux model saved with BSON.jl (.bson) | `fmt_flux.py` | [FORMAT-flux](../../formats/FORMAT-flux.md) |
| [gguf](gguf.svg) | GGUF model file (.gguf) | `fmt_gguf.py` | [FORMAT-gguf](../../formats/FORMAT-gguf.md) |
| [gzip](gzip.svg) | gzip file (.gz) | `fmt_gzip.py` | parser code, public spec |
| [hailo](hailo.svg) | Hailo compiled model (.hef) | `fmt_hailo.py` | [FORMAT-hailo](../../formats/FORMAT-hailo.md) |
| [hdf5](hdf5.svg) | HDF5 file (.h5, .hdf5) | `fmt_hdf5.py` | [FORMAT-hdf5](../../formats/FORMAT-hdf5.md) |
| [hickle](hickle.svg) | hickle file (.hkl) | `fmt_hickle.py` | [FORMAT-hickle](../../formats/FORMAT-hickle.md) |
| [imgdnn](imgdnn.svg) | Imagination IMGDNN binary | `fmt_imgdnn.py` | [FORMAT-imgdnn](../../formats/FORMAT-imgdnn.md) |
| [java-serialization](java-serialization.svg) | Java serialized objects (.ser, Weka .model) | `fmt_java-serialization.py` | [FORMAT-java-serialization](../../formats/FORMAT-java-serialization.md) |
| [jax-export](jax-export.svg) | JAX exported function (jax.export serialized) | `fmt_jax-export.py` | [FORMAT-jax-export](../../formats/FORMAT-jax-export.md) |
| [joblib](joblib.svg) | joblib file (.joblib, .pkl) | `fmt_joblib.py` | [FORMAT-joblib](../../formats/FORMAT-joblib.md) |
| [json](json.svg) | JSON text (.json) | `fmt_json.py` | parser code, public spec |
| [kann](kann.svg) | Kalray KaNN model | `fmt_kann.py` | [FORMAT-kann](../../formats/FORMAT-kann.md) |
| [keras](keras.svg) | Keras model (.keras) | `fmt_keras.py` | [FORMAT-keras](../../formats/FORMAT-keras.md) |
| [kmodel](kmodel.svg) | Kendryte K210/K510 model (.kmodel) | `fmt_kmodel.py` | [FORMAT-kmodel](../../formats/FORMAT-kmodel.md) |
| [lasagne](lasagne.svg) | Lasagne / nolearn network (.pkl) | `fmt_lasagne.py` | [FORMAT-lasagne](../../formats/FORMAT-lasagne.md) |
| [lightgbm](lightgbm.svg) | LightGBM model (.txt) | `fmt_lightgbm.py` | [FORMAT-lightgbm](../../formats/FORMAT-lightgbm.md) |
| [litertlm](litertlm.svg) | LiteRT-LM bundle (.litertlm) | `fmt_litertlm.py` | [FORMAT-litertlm](../../formats/FORMAT-litertlm.md) |
| [macho](macho.svg) | Mach-O executable or library (macOS, iOS) | `fmt_macho.py` | [FORMAT-macho](../../formats/FORMAT-macho.md) |
| [mediapipe](mediapipe.svg) | MediaPipe task bundle (.task) | `fmt_mediapipe.py` | [FORMAT-mediapipe](../../formats/FORMAT-mediapipe.md) |
| [megengine](megengine.svg) | MegEngine model (.mge) | `fmt_megengine.py` | [FORMAT-megengine](../../formats/FORMAT-megengine.md) |
| [mindir](mindir.svg) | MindSpore model (.mindir) | `fmt_mindir.py` | [FORMAT-mindir](../../formats/FORMAT-mindir.md) |
| [mlir](mlir.svg) | MLIR bytecode (.mlirbc) | `fmt_mlir.py` | [FORMAT-mlir](../../formats/FORMAT-mlir.md) |
| [mlnet](mlnet.svg) | ML.NET model (.zip) | `fmt_mlnet.py` | [FORMAT-mlnet](../../formats/FORMAT-mlnet.md) |
| [mnn](mnn.svg) | MNN model (.mnn) | `fmt_mnn.py` | [FORMAT-mnn](../../formats/FORMAT-mnn.md) |
| [msgpack](msgpack.svg) | MessagePack (.msgpack) | `fmt_msgpack.py` | [FORMAT-msgpack](../../formats/FORMAT-msgpack.md) |
| [mslite](mslite.svg) | MindSpore Lite model (.ms) | `fmt_mslite.py` | [FORMAT-mslite](../../formats/FORMAT-mslite.md) |
| [mxnet](mxnet.svg) | MXNet model (-symbol.json + .params) | `fmt_mxnet.py` | [FORMAT-mxnet](../../formats/FORMAT-mxnet.md) |
| [ncnn](ncnn.svg) | ncnn model (.param + .bin) | `fmt_ncnn.py` | [FORMAT-ncnn](../../formats/FORMAT-ncnn.md) |
| [nnabla](nnabla.svg) | Neural Network Libraries model (.nnp, .nnb) | `fmt_nnabla.py` | [FORMAT-nnabla](../../formats/FORMAT-nnabla.md) |
| [nnc](nnc.svg) | Samsung Exynos NPU model (.nnc) | `fmt_nnc.py` | [FORMAT-nnc](../../formats/FORMAT-nnc.md) |
| [nnef](nnef.svg) | NNEF model (graph.nnef + one .dat per tensor) | `fmt_nnef.py` | [FORMAT-nnef](../../formats/FORMAT-nnef.md) |
| [nnr](nnr.svg) | MPEG compressed neural network (NNR, ISO/IEC 15938-17) | `fmt_nnr.py` | [FORMAT-nnr](../../formats/FORMAT-nnr.md) |
| [numpy](numpy.svg) | NumPy array files (.npy, .npz) | `fmt_numpy.py` | [FORMAT-numpy](../../formats/FORMAT-numpy.md) |
| [om](om.svg) | Huawei Ascend offline model (.om) | `fmt_om.py` | [FORMAT-om](../../formats/FORMAT-om.md) |
| [onednn](onednn.svg) | oneDNN graph dump (.json) | `fmt_onednn.py` | [FORMAT-onednn](../../formats/FORMAT-onednn.md) |
| [onnx](onnx.svg) | ONNX model (.onnx) | `fmt_onnx.py` | [FORMAT-onnx](../../formats/FORMAT-onnx.md) |
| [openvino](openvino.svg) | OpenVINO IR (.xml + .bin) | `fmt_openvino.py` | [FORMAT-openvino](../../formats/FORMAT-openvino.md) |
| [paddle-lite](paddle-lite.svg) | Paddle Lite optimized model (.nb) | `fmt_paddle-lite.py` | [FORMAT-paddle](../../formats/FORMAT-paddle.md) (P5) |
| [paddle](paddle.svg) | PaddlePaddle inference model (.pdmodel + .pdiparams) | `fmt_paddle.py` | [FORMAT-paddle](../../formats/FORMAT-paddle.md) |
| [pe](pe.svg) | Windows executable or DLL (Portable Executable) | `fmt_pe.py` | [FORMAT-pe](../../formats/FORMAT-pe.md) |
| [pickle](pickle.svg) | Python pickle (.pkl, data.pkl) | `fmt_pickle.py` | parser code, public spec |
| [protobuf-text](protobuf-text.svg) | Protocol Buffers text format (.pbtxt, .prototxt) | `fmt_protobuf-text.py` | [FORMAT-protobuf-text](../../formats/FORMAT-protobuf-text.md) |
| [protobuf](protobuf.svg) | Protocol Buffers message (binary) | `fmt_protobuf.py` | parser code, public spec |
| [pytorch](pytorch.svg) | PyTorch checkpoint (.pt, .pth, .bin) | `fmt_pytorch.py` | [FORMAT-pytorch](../../formats/FORMAT-pytorch.md) |
| [qnn](qnn.svg) | Qualcomm QNN converter output (_net.json + .bin) | `fmt_qnn.py` | [FORMAT-qnn](../../formats/FORMAT-qnn.md) |
| [rar](rar.svg) | RAR archive (.rar) | `fmt_rar.py` | parser code, public spec |
| [rknn](rknn.svg) | Rockchip NPU model (.rknn) | `fmt_rknn.py` | [FORMAT-rknn](../../formats/FORMAT-rknn.md) |
| [safetensors](safetensors.svg) | safetensors (.safetensors) | `fmt_safetensors.py` | [FORMAT-safetensors](../../formats/FORMAT-safetensors.md) |
| [sentencepiece](sentencepiece.svg) | SentencePiece tokenizer (.model) | `fmt_sentencepiece.py` | [FORMAT-sentencepiece](../../formats/FORMAT-sentencepiece.md) |
| [sevenzip](sevenzip.svg) | 7-Zip archive (.7z) | `fmt_sevenzip.py` | parser code, public spec |
| [sklearn](sklearn.svg) | scikit-learn model (.pkl, .joblib) | `fmt_sklearn.py` | [FORMAT-sklearn](../../formats/FORMAT-sklearn.md) |
| [snapml](snapml.svg) | SnapML model (.dnn) | `fmt_snapml.py` | [FORMAT-snapml](../../formats/FORMAT-snapml.md) |
| [tar](tar.svg) | tar archive (.tar) | `fmt_tar.py` | parser code, public spec |
| [tengine](tengine.svg) | Tengine model (.tmfile) | `fmt_tengine.py` | [FORMAT-tengine](../../formats/FORMAT-tengine.md) |
| [tensorrt](tensorrt.svg) | TensorRT engine (.engine, .plan, .trt) | `fmt_tensorrt.py` | [FORMAT-tensorrt](../../formats/FORMAT-tensorrt.md) |
| [tensorstore-ocdbt](tensorstore-ocdbt.svg) | TensorStore OCDBT database (Orbax checkpoints) | `fmt_tensorstore-ocdbt.py` | [FORMAT-tensorstore-ocdbt](../../formats/FORMAT-tensorstore-ocdbt.md) |
| [tf-table](tf-table.svg) | TensorFlow / LevelDB sorted-string table (.index) | `fmt_tf-table.py` | [FORMAT-tf-table](../../formats/FORMAT-tf-table.md) |
| [tf](tf.svg) | TensorFlow SavedModel, checkpoints and frozen graphs | `fmt_tf.py` | [FORMAT-tf](../../formats/FORMAT-tf.md) |
| [tflite](tflite.svg) | TensorFlow Lite model (.tflite) | `fmt_tflite.py` | [FORMAT-tflite](../../formats/FORMAT-tflite.md) |
| [tfrecord](tfrecord.svg) | TFRecord file (.tfrecord) | `fmt_tfrecord.py` | [FORMAT-tfrecord](../../formats/FORMAT-tfrecord.md) |
| [tnn](tnn.svg) | TNN model (.tnnproto + .tnnmodel) | `fmt_tnn.py` | [FORMAT-tnn](../../formats/FORMAT-tnn.md) |
| [torch](torch.svg) | Lua Torch7 model (.t7) | `fmt_torch.py` | [FORMAT-torch](../../formats/FORMAT-torch.md) |
| [tosa](tosa.svg) | TOSA graph (.tosa) | `fmt_tosa.py` | [FORMAT-tosa](../../formats/FORMAT-tosa.md) |
| [transformers](transformers.svg) | Hugging Face model folder (Transformers) | `fmt_transformers.py` | [FORMAT-transformers](../../formats/FORMAT-transformers.md) |
| [tvm](tvm.svg) | Apache TVM compiled model (graph JSON + params + library) | `fmt_tvm.py` | [FORMAT-tvm](../../formats/FORMAT-tvm.md) |
| [ubjson](ubjson.svg) | Universal Binary JSON (.ubj) | `fmt_ubjson.py` | [FORMAT-ubjson](../../formats/FORMAT-ubjson.md) |
| [uff](uff.svg) | NVIDIA UFF model (.uff) | `fmt_uff.py` | [FORMAT-uff](../../formats/FORMAT-uff.md) |
| [vnnmodel](vnnmodel.svg) | VN model (.vnnmodel) | `fmt_vnnmodel.py` | [FORMAT-vnnmodel](../../formats/FORMAT-vnnmodel.md) |
| [weka](weka.svg) | Weka model (.model) | `fmt_weka.py` | [FORMAT-weka](../../formats/FORMAT-weka.md) |
| [xgboost](xgboost.svg) | XGBoost model (.ubj, .json, legacy .bin) | `fmt_xgboost.py` | [FORMAT-xgboost](../../formats/FORMAT-xgboost.md) |
| [xml](xml.svg) | XML text (.xml) | `fmt_xml.py` | parser code, public spec |
| [xmodel](xmodel.svg) | Vitis AI model (.xmodel) | `fmt_xmodel.py` | [FORMAT-xmodel](../../formats/FORMAT-xmodel.md) |
| [xz](xz.svg) | xz file (.xz) | `fmt_xz.py` | parser code, public spec |
| [zarr](zarr.svg) | Zarr array store (folder or zip) | `fmt_zarr.py` | [FORMAT-zarr](../../formats/FORMAT-zarr.md) |
| [zip](zip.svg) | ZIP archive (.zip, and many model formats) | `fmt_zip.py` | parser code, public spec |
