"""Two-host conformance and differential harness: every (plugin, fixture) pair is parsed by the Rust host
(the ``pparse`` binary) and the Python host (``python -m thirdparty.pparse``) for every plugin kind that is
available, in every mode, and all the binary store dumps must be equal byte for byte.

Modes: a budget of one substep against the default, fresh contexts against reused, and both together.
The dump is deterministic (spec/store-dump.md), so any difference is a bug in one host or a plugin.

Adding a plugin/fixture pair is one line in ``PAIRS``: the plugin's crate name (its built library is found
under rust/target), its Python plugin module, and a fixture path.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

from tests.test_loaders import HAVE_WASMTIME, PYDIR, TARGET

ROOT = os.path.abspath(os.path.join(PYDIR, ".."))
RUST = os.path.join(ROOT, "rust")
FIXTURES = os.path.join(ROOT, "fixtures")

# (plugin id, Rust crate library name, Python plugin module, fixture)
PAIRS = [
    ("conformance", "pparse_plugin_conformance", "thirdparty.pparse.examples.conformance", "conformance/all.lrec"),
    # The json plugin has no Python build: native and WASM only.
    ("json", "pparse_plugin_json", None, "mixed.json"),
    ("json", "pparse_plugin_json", None, "nested.json"),
    ("json", "pparse_plugin_json", None, "duplicates.json"),
    # safetensors asks for a json child, so the json plugin sits beside it.
    ("safetensors", "pparse_plugin_safetensors", None, "model.safetensors", [("json", "pparse_plugin_json")]),
    ("safetensors", "pparse_plugin_safetensors", None, "model-00001-of-00002.safetensors", [("json", "pparse_plugin_json")]),
    # gzip derives its data with the deflate codec; the tar inside weights.tar.gz needs tar, safetensors and json.
    ("gzip", "pparse_plugin_gzip", None, "single.gz", [("deflate", "pparse_plugin_deflate")]),
    ("gzip", "pparse_plugin_gzip", None, "multi.gz", [("deflate", "pparse_plugin_deflate")]),
    ("gzip", "pparse_plugin_gzip", None, "weights.tar.gz", [("deflate", "pparse_plugin_deflate"), ("tar", "pparse_plugin_tar"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("sevenzip", "pparse_plugin_sevenzip", None, "files.7z", [("lzma", "pparse_plugin_lzma"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("sevenzip", "pparse_plugin_sevenzip", None, "ppmd.7z", [("ppmd", "pparse_plugin_ppmd"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("rar", "pparse_plugin_rar", None, "rar5.rar", [("unrar", "pparse_plugin_unrar")]),
    ("rar", "pparse_plugin_rar", None, "rar4.rar", [("unrar", "pparse_plugin_unrar")]),
    ("rar", "pparse_plugin_rar", None, "rar5_odd.rar"),
    ("rar", "pparse_plugin_rar", None, "rar4_odd.rar"),
    ("tar", "pparse_plugin_tar", None, "ustar.tar", [("gzip", "pparse_plugin_gzip"), ("deflate", "pparse_plugin_deflate"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("tar", "pparse_plugin_tar", None, "gnu.tar", [("gzip", "pparse_plugin_gzip"), ("deflate", "pparse_plugin_deflate"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("tar", "pparse_plugin_tar", None, "pax.tar", [("gzip", "pparse_plugin_gzip"), ("deflate", "pparse_plugin_deflate"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("tar", "pparse_plugin_tar", None, "weights.tar", [("gzip", "pparse_plugin_gzip"), ("deflate", "pparse_plugin_deflate"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("pickle", "pparse_plugin_pickle", None, "sample-p0.pkl"),
    ("pickle", "pparse_plugin_pickle", None, "sample-p2.pkl"),
    ("pickle", "pparse_plugin_pickle", None, "sample-p4.pkl"),
    ("pickle", "pparse_plugin_pickle", None, "sample-p5.pkl"),
    # zip: members are decoded with the deflate codec; recognised contents get thunks of the other parsers.
    ("zip", "pparse_plugin_zip", None, "stored.zip", [("deflate", "pparse_plugin_deflate"), ("gzip", "pparse_plugin_gzip"), ("tar", "pparse_plugin_tar"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("zip", "pparse_plugin_zip", None, "deflated.zip", [("deflate", "pparse_plugin_deflate"), ("gzip", "pparse_plugin_gzip"), ("tar", "pparse_plugin_tar"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("zip", "pparse_plugin_zip", None, "descriptor.zip", [("deflate", "pparse_plugin_deflate"), ("gzip", "pparse_plugin_gzip"), ("tar", "pparse_plugin_tar"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("zip", "pparse_plugin_zip", None, "zip64.zip", [("deflate", "pparse_plugin_deflate"), ("gzip", "pparse_plugin_gzip"), ("tar", "pparse_plugin_tar"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("zip", "pparse_plugin_zip", None, "methods.zip", [(c, "pparse_plugin_" + c) for c in ("deflate", "bzip2", "lzma", "zstd")]),
    ("nnr", "pparse_plugin_nnr", None, "parts.nnc", [("deepcabac", "pparse_plugin_deepcabac"), ("protobuf", "pparse_plugin_protobuf")]),
    ("zip", "pparse_plugin_zip", None, "sample.npz", [("numpy", "pparse_plugin_numpy"), ("deflate", "pparse_plugin_deflate"), ("gzip", "pparse_plugin_gzip"), ("tar", "pparse_plugin_tar"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    # pytorch: a zip child (members), a pickle child (the object), the tensors from both.
    ("pytorch", "pparse_plugin_pytorch", None, "torch.pt", [("zip", "pparse_plugin_zip"), ("pickle", "pparse_plugin_pickle"), ("deflate", "pparse_plugin_deflate")]),
    ("pytorch", "pparse_plugin_pytorch", None, "torch-legacy.pt", [("zip", "pparse_plugin_zip"), ("pickle", "pparse_plugin_pickle"), ("deflate", "pparse_plugin_deflate")]),
    ("pytorch", "pparse_plugin_pytorch", None, "torch-sd.pt", [("zip", "pparse_plugin_zip"), ("pickle", "pparse_plugin_pickle"), ("deflate", "pparse_plugin_deflate")]),
    ("pytorch", "pparse_plugin_pytorch", None, "torch-module.pt", [("zip", "pparse_plugin_zip"), ("pickle", "pparse_plugin_pickle"), ("deflate", "pparse_plugin_deflate")]),
    ("pytorch", "pparse_plugin_pytorch", None, "torch-v3.pt", [("zip", "pparse_plugin_zip"), ("pickle", "pparse_plugin_pickle"), ("deflate", "pparse_plugin_deflate")]),
    # The Python RPC plugin and its Rust port (native, wasm) must give the same store.
    ("safetensors_index", "pparse_plugin_safetensors_index", "thirdparty.pparse.examples.safetensors_index", "model.safetensors.index.json", [("json", "pparse_plugin_json")]),
    # flatbuffers: the tflite profile comes from bundles/ (copied beside the plugin); metadata.tflite nests a second schema.
    ("flatbuffers", "pparse_plugin_flatbuffers", None, "tiny.tflite"),
    ("flatbuffers", "pparse_plugin_flatbuffers", None, "metadata.tflite"),
    ("protobuf", "pparse_plugin_protobuf", None, "plain.onnx"),
    ("protobuf", "pparse_plugin_protobuf", None, "external.onnx"),
    ("protobuf", "pparse_plugin_protobuf", None, "frozen.pb"),
    ("hdf5", "pparse_plugin_hdf5", None, "new-latest.h5"),
    ("hdf5", "pparse_plugin_hdf5", None, "earliest.h5"),
    ("hdf5", "pparse_plugin_hdf5", None, "hdf5/filters.h5"),
    ("hdf5", "pparse_plugin_hdf5", None, "hdf5/external.h5"),
    ("hdf5", "pparse_plugin_hdf5", None, "hdf5/virtual.h5"),
    ("keras", "pparse_plugin_keras", None, "func.keras", [("zip", "pparse_plugin_zip"), ("hdf5", "pparse_plugin_hdf5"), ("json", "pparse_plugin_json"), ("deflate", "pparse_plugin_deflate")]),
    ("keras", "pparse_plugin_keras", None, "seq-legacy.h5", [("zip", "pparse_plugin_zip"), ("hdf5", "pparse_plugin_hdf5"), ("json", "pparse_plugin_json"), ("deflate", "pparse_plugin_deflate")]),
    ("keras", "pparse_plugin_keras", None, "shard.weights.json", [("zip", "pparse_plugin_zip"), ("hdf5", "pparse_plugin_hdf5"), ("json", "pparse_plugin_json"), ("deflate", "pparse_plugin_deflate")]),
    ("gguf", "pparse_plugin_gguf", None, "plain.gguf"),
    ("gguf", "pparse_plugin_gguf", None, "big-endian.gguf"),
    ("gguf", "pparse_plugin_gguf", None, "v1.gguf"),
    # stream: one compressed file, with the codec of each format.
    ("stream", "pparse_plugin_stream", None, "text.sz", [("snappy", "pparse_plugin_snappy")]),
    ("stream", "pparse_plugin_stream", None, "text.bz2", [("bzip2", "pparse_plugin_bzip2")]),
    ("stream", "pparse_plugin_stream", None, "text.lz4", [("lz4", "pparse_plugin_lz4")]),
    ("stream", "pparse_plugin_stream", None, "text.xz", [("lzma", "pparse_plugin_lzma")]),
    ("stream", "pparse_plugin_stream", None, "text.lzma", [("lzma", "pparse_plugin_lzma")]),
    ("stream", "pparse_plugin_stream", None, "text.zlib", [("deflate", "pparse_plugin_deflate")]),
    # checkpoints: metadata in one file, values in others.
    ("flatbuffers", "pparse_plugin_flatbuffers", None, "modern.circle"),
    ("flatbuffers", "pparse_plugin_flatbuffers", None, "small.armnn"),
    ("flatbuffers", "pparse_plugin_flatbuffers", None, "tiny.kgraph"),
    ("flatbuffers", "pparse_plugin_flatbuffers", None, "tiny.mnn"),
    ("flatbuffers", "pparse_plugin_flatbuffers", None, "conv2d.tosa"),
    ("flatbuffers", "pparse_plugin_flatbuffers", None, "float32.jax"),
    ("litertlm", "pparse_plugin_litertlm", None, "sections.litertlm", [("deflate", "pparse_plugin_deflate")]),
    ("protobuf", "pparse_plugin_protobuf", None, "paddle.pdmodel"),
    ("protobuf", "pparse_plugin_protobuf", None, "config.pbtxt"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/data.idv"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/schema.idv"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/predict.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/termxf.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/concat.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/terms.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/onnx.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/loader.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/scaler.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/pixels.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/normalizer.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/affine_sparse.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/affine.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/tweedie.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/forest.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/multiclass.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/legacy.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/sparse.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/linear.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/copy.key"),
    ("mlnet", "pparse_plugin_mlnet", None, "mlnet/chain.key"),
    ("catboost", "pparse_plugin_catboost", None, "catboost/lossguide.cbm"),
    ("catboost", "pparse_plugin_catboost", None, "catboost/multiclass.cbm"),
    ("catboost", "pparse_plugin_catboost", None, "catboost/regression.cbm"),
    ("catboost", "pparse_plugin_catboost", None, "catboost/categorical.cbm"),
    ("xgboost", "pparse_plugin_xgboost", None, "xgboost/multiclass.model"),
    ("xgboost", "pparse_plugin_xgboost", None, "xgboost/gblinear.model"),
    ("xgboost", "pparse_plugin_xgboost", None, "xgboost/dart.model"),
    ("xgboost", "pparse_plugin_xgboost", None, "xgboost/gbtree.model"),
    ("lightgbm", "pparse_plugin_lightgbm", None, "lightgbm/regression.txt"),
    ("lightgbm", "pparse_plugin_lightgbm", None, "lightgbm/multiclass.txt"),
    ("lightgbm", "pparse_plugin_lightgbm", None, "lightgbm/categorical.txt"),
    ("lightgbm", "pparse_plugin_lightgbm", None, "lightgbm/linear.txt"),
    ("imgdnn", "pparse_plugin_imgdnn", None, "imgdnn/tiny.params"),
    ("imgdnn", "pparse_plugin_imgdnn", None, "imgdnn/tiny.json"),
    ("vnnmodel", "pparse_plugin_vnnmodel", None, "vnnmodel/one.vnnmodel"),
    ("vnnmodel", "pparse_plugin_vnnmodel", None, "vnnmodel/layers.vnnmodel"),
    ("cambricon", "pparse_plugin_cambricon", None, "cambricon/old.cambricon"),
    ("cambricon", "pparse_plugin_cambricon", None, "cambricon/kernels.cambricon"),
    ("cambricon", "pparse_plugin_cambricon", None, "cambricon/binary.cambricon"),
    ("cambricon", "pparse_plugin_cambricon", None, "cambricon/text.cambricon"),
    ("tensorrt", "pparse_plugin_tensorrt", None, "tensorrt/payload-ef.engine"),
    ("tensorrt", "pparse_plugin_tensorrt", None, "tensorrt/payload.engine"),
    ("tensorrt", "pparse_plugin_tensorrt", None, "tensorrt/tagged-modern.engine"),
    ("tensorrt", "pparse_plugin_tensorrt", None, "tensorrt/tagged.trt"),
    ("tensorrt", "pparse_plugin_tensorrt", None, "tensorrt/sections.plan"),
    ("tensorrt", "pparse_plugin_tensorrt", None, "tensorrt/modern.engine"),
    ("tensorrt", "pparse_plugin_tensorrt", None, "tensorrt/raw60.trt"),
    ("tensorrt", "pparse_plugin_tensorrt", None, "tensorrt/raw0.trt"),
    ("hef", "pparse_plugin_hef", None, "hailo/graph.hef"),
    ("om", "pparse_plugin_om", None, "om/camera.om"),
    ("om", "pparse_plugin_om", None, "om/encrypted.om"),
    ("om", "pparse_plugin_om", None, "om/narrow.om"),
    ("om", "pparse_plugin_om", None, "om/model.om"),
    ("samsung_nnc", "pparse_plugin_samsung_nnc", None, "nnc/v28.ncp"),
    ("samsung_nnc", "pparse_plugin_samsung_nnc", None, "nnc/v27.ncp"),
    ("samsung_nnc", "pparse_plugin_samsung_nnc", None, "nnc/v29.nnc"),
    ("samsung_nnc", "pparse_plugin_samsung_nnc", None, "nnc/v28.nnc"),
    ("qnn", "pparse_plugin_qnn", None, "qnn/wrapped.bin"),
    ("qnn", "pparse_plugin_qnn", None, "qnn/context.bin"),
    ("hef", "pparse_plugin_hef", None, "hailo/v3.hef"),
    ("hef", "pparse_plugin_hef", None, "hailo/v2.hef"),
    ("hef", "pparse_plugin_hef", None, "hailo/v1.hef"),
    ("hef", "pparse_plugin_hef", None, "hailo/v0.hef"),
    ("espdl", "pparse_plugin_espdl", None, "espdl/pdl3.espdl"),
    ("espdl", "pparse_plugin_espdl", None, "espdl/pdl2.espdl"),
    ("espdl", "pparse_plugin_espdl", None, "espdl/gemm_c.espdl"),
    ("kmodel", "pparse_plugin_kmodel", None, "kmodel/v7.kmodel"),
    ("kmodel", "pparse_plugin_kmodel", None, "kmodel/v6.kmodel"),
    ("kmodel", "pparse_plugin_kmodel", None, "kmodel/v5.kmodel"),
    ("kmodel", "pparse_plugin_kmodel", None, "kmodel/v4.kmodel"),
    ("kmodel", "pparse_plugin_kmodel", None, "kmodel/v3.kmodel"),
    ("rknn", "pparse_plugin_rknn", None, "rknn/commands.rknn"),
    ("rknn", "pparse_plugin_rknn", None, "rknn/rv1106.rknn"),
    ("rknn", "pparse_plugin_rknn", None, "rknn/custom.rknn"),
    ("rknn", "pparse_plugin_rknn", None, "rknn/legacy.rknn"),
    ("rknn", "pparse_plugin_rknn", None, "rknn/tiny.rknn"),
    ("pickle", "pparse_plugin_pickle", None, "lasagne/net.joblib"),
    ("nd4j", "pparse_plugin_nd4j", None, "dl4j/CustomLayerExample_Output_100b6_double.bin"),
    ("bigdl_weights", "pparse_plugin_bigdl_weights", None, "bigdl/weight"),
    ("nnb", "pparse_plugin_nnb", None, "nnabla/functions.nnb"),
    ("nnb", "pparse_plugin_nnb", None, "nnabla/int16.nnb"),
    ("nnb", "pparse_plugin_nnb", None, "nnabla/model.nnb"),
    ("espresso", "pparse_plugin_espresso", None, "espresso/model.espresso.weights"),
    ("tvm", "pparse_plugin_tvm", None, "tvm/constant.ro"),
    ("tvm", "pparse_plugin_tvm", None, "tvm/modern.params"),
    ("tvm", "pparse_plugin_tvm", None, "tvm/legacy.params"),
    ("dot", "pparse_plugin_dot", None, "dot/undirected.gv"),
    ("dot", "pparse_plugin_dot", None, "dot/grammar.dot"),
    ("dot", "pparse_plugin_dot", None, "dot/onnx.dot"),
    ("dot", "pparse_plugin_dot", None, "dot/fx.dot"),
    ("cuda_fatbin", "pparse_plugin_cuda_fatbin", None, "cuda_fatbin/tiny.fatbin"),
    ("macho", "pparse_plugin_macho", None, "macho/universal.dylib"),
    ("macho", "pparse_plugin_macho", None, "macho/tiny_be32.dylib"),
    ("macho", "pparse_plugin_macho", None, "macho/tiny.dylib"),
    ("pe", "pparse_plugin_pe", None, "pe/tiny32.dll"),
    ("pe", "pparse_plugin_pe", None, "pe/tiny.dll"),
    ("elf", "pparse_plugin_elf", None, "elf/gpu.so"),
    ("elf", "pparse_plugin_elf", None, "elf/extended.so"),
    ("elf", "pparse_plugin_elf", None, "elf/sectionless.so"),
    ("elf", "pparse_plugin_elf", None, "elf/tiny_be32.o"),
    ("elf", "pparse_plugin_elf", None, "elf/tiny.so"),
    ("java", "pparse_plugin_java", None, "java/jdk.ser"),
    ("java", "pparse_plugin_java", None, "java/handles.ser"),
    ("java", "pparse_plugin_java", None, "java/custom.ser"),
    ("java", "pparse_plugin_java", None, "java/external.ser"),
    ("java", "pparse_plugin_java", None, "java/fields.ser"),
    ("ubjson", "pparse_plugin_ubjson", None, "ubjson/types.ubj"),
    ("bson", "pparse_plugin_bson", None, "bson/types.bson"),
    ("megengine", "pparse_plugin_megengine", None, "megengine/tiny.mge"),
    ("nnef", "pparse_plugin_nnef", None, "nnef/weights/w.dat"),
    ("nnef", "pparse_plugin_nnef", None, "nnef/graph.quant"),
    ("nnef", "pparse_plugin_nnef", None, "nnef/graph.nnef"),
    ("cntk", "pparse_plugin_cntk", None, "cntk/tiny_v1.cmf"),
    ("torch7", "pparse_plugin_torch7", None, "torch7/gmodule.t7"),
    ("torch7", "pparse_plugin_torch7", None, "torch7/tiny_ascii.t7"),
    ("torch7", "pparse_plugin_torch7", None, "torch7/tiny.t7"),
    ("barracuda", "pparse_plugin_barracuda", None, "barracuda/half_v18.nn"),
    ("barracuda", "pparse_plugin_barracuda", None, "barracuda/tiny.nn"),
    ("mxnet", "pparse_plugin_mxnet", None, "mxnet/scalar-v3.params"),
    ("mxnet", "pparse_plugin_mxnet", None, "mxnet/dense-v1.params"),
    ("mxnet", "pparse_plugin_mxnet", None, "mxnet/tiny-0000.params"),
    ("tengine", "pparse_plugin_tengine", None, "tengine/tiny.tmfile"),
    ("tnn", "pparse_plugin_tnn", None, "tnn/packed.tnnmodel"),
    ("tnn", "pparse_plugin_tnn", None, "tnn/packed.tnnproto"),
    ("ncnn", "pparse_plugin_ncnn", None, "ncnn/tiny.param.bin"),
    ("ncnn", "pparse_plugin_ncnn", None, "ncnn/tiny.param"),
    ("mil_blob", "pparse_plugin_mil_blob", None, "coreml/program.mlpackage/Data/com.apple.CoreML/weights/weight.bin"),
    ("xml", "pparse_plugin_xml", None, "every.xml"),
    ("protobuf", "pparse_plugin_protobuf", None, "caffe.prototxt"),
    ("protobuf", "pparse_plugin_protobuf", None, "caffe.caffemodel"),
    ("paddle_params", "pparse_plugin_paddle_params", None, "paddle.pdiparams"),
    *[("mlir", "pparse_plugin_mlir", None, "mlir-%s.mlirbc" % f) for f in ("empty-v0", "func-v1", "dense-v4", "resource-v6", "vhlo")],
    ("paddle_lite", "pparse_plugin_paddle_lite", None, "paddle-v1.nb", [("flatbuffers", "pparse_plugin_flatbuffers")]),
    ("paddle_lite", "pparse_plugin_paddle_lite", None, "paddle-v2.nb", [("flatbuffers", "pparse_plugin_flatbuffers")]),
    ("tfrecord", "pparse_plugin_tfrecord", None, "records.tfrecord"),
    ("tfrecord", "pparse_plugin_tfrecord", None, "events.out.tfevents.1700000000.host"),
    ("tf_table", "pparse_plugin_tf_table", None, "bundle.index", [("snappy", "pparse_plugin_snappy")]),
    ("tf_table", "pparse_plugin_tf_table", None, "sliced.ckpt", [("snappy", "pparse_plugin_snappy")]),
    ("tf_table", "pparse_plugin_tf_table", None, "plain.sst", [("snappy", "pparse_plugin_snappy")]),
    ("msgpack", "pparse_plugin_msgpack", None, "state.msgpack"),
    ("msgpack", "pparse_plugin_msgpack", None, "chunked.msgpack"),
    ("zarr", "pparse_plugin_zarr", None, "zarr/zarr.json", [("json", "pparse_plugin_json"), ("zstd", "pparse_plugin_zstd")]),
    ("ocdbt", "pparse_plugin_ocdbt", None, "ocdbt/manifest.ocdbt", [("zstd", "pparse_plugin_zstd"), ("zarr", "pparse_plugin_zarr"), ("json", "pparse_plugin_json")]),
    ("ocdbt", "pparse_plugin_ocdbt", None, "orbax/manifest.ocdbt", [("zstd", "pparse_plugin_zstd"), ("zarr", "pparse_plugin_zarr"), ("json", "pparse_plugin_json")]),
    # numpy: an array of objects has a pickle child. An .npz is the zip plugin's npz profile (below: sample.npz).
    ("numpy", "pparse_plugin_numpy", None, "matrix.npy"),
    ("numpy", "pparse_plugin_numpy", None, "records.npy"),
    ("numpy", "pparse_plugin_numpy", None, "objects.npy", [("pickle", "pparse_plugin_pickle")]),
]

MODES = {
    "default": [],
    "budget-1": ["--budget", "1"],
    "fresh": ["--fresh-contexts"],
    "budget-1-fresh": ["--budget", "1", "--fresh-contexts"],
    # The load order changes node ids, so each order is compared against its own first run (rule 42).
    "depth": ["--order", "depth"],
    "depth-budget-1": ["--order", "depth", "--budget", "1"],
}


def rust_binary():
    """The Rust host, built if needed; ``None`` when cargo cannot build it here."""
    exe = os.path.join(TARGET, "debug", "pparse")
    try:
        subprocess.run(["cargo", "build", "--offline", "-p", "pparse-host"], cwd=RUST, check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        return exe if os.path.exists(exe) else None
    return exe


def plugin_dirs(root, plugin, lib, module, extra=()):
    """{kind: directory} holding the plugin in each kind that is available."""
    out = {}
    if module is not None:
        d = os.path.join(root, plugin, "rpc")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, plugin + ".pparse-rpc"), "w") as f:
            f.write("exec %s\narg -m\narg %s\nenv PYTHONPATH=%s\n" % (sys.executable, module, os.path.abspath(PYDIR)))
        out["rpc"] = d
        # The RPC plugin's helpers (a json child, ...) are native plugins beside it.
        for pid, library in extra:
            for sub in ("release", "debug"):
                so = os.path.join(TARGET, sub, "lib%s.so" % library)
                if os.path.exists(so):
                    shutil.copy(so, os.path.join(d, pid + ".so"))
                    break
    for pid, library in [(plugin, lib)] + list(extra):
        for sub in ("release", "debug"):
            so = os.path.join(TARGET, sub, "lib%s.so" % library)
            if os.path.exists(so):
                d = os.path.join(root, plugin, "native")
                os.makedirs(d, exist_ok=True)
                shutil.copy(so, os.path.join(d, pid + ".so"))
                out["native"] = d
                break
        wasm = os.path.join(TARGET, "wasm32v1-none", "release", library + ".wasm")
        if os.path.exists(wasm):
            d = os.path.join(root, plugin, "wasm")
            os.makedirs(d, exist_ok=True)
            shutil.copy(wasm, os.path.join(d, pid + ".wasm"))
            out["wasm"] = d
    if plugin in ("flatbuffers", "protobuf"):
        # The plugin's profiles come from the schema bundles next to it.
        for d in out.values():
            for name in os.listdir(os.path.join(ROOT, "bundles")):
                shutil.copy(os.path.join(ROOT, "bundles", name), os.path.join(d, name))
    return out


def run_host(host, rust, fixture, plugins, extra):
    cmd = [rust] if host == "rust" else [sys.executable, "-m", "thirdparty.pparse"]
    env = dict(os.environ, PYTHONPATH=os.path.abspath(PYDIR))
    env.pop("PPARSE_PLUGINS", None)
    return subprocess.run(cmd + ["parse", fixture, "--plugins", plugins, "--dump", "bin"] + extra, capture_output=True, env=env)


class TwoHosts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rust = rust_binary()
        cls.tmp = tempfile.mkdtemp(prefix="pparse-two-host-")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def check_pair(self, plugin, lib, module, fixture, extra=()):
        if self.rust is None:
            self.skipTest("the Rust host cannot be built here")
        dirs = plugin_dirs(self.tmp, plugin, lib, module, extra)
        fixture = os.path.join(FIXTURES, fixture)
        runs = [
            (kind, host, mode, d, list(extra))
            for kind, d in dirs.items()
            for host in ("rust", "python")
            if not (host == "python" and kind == "wasm" and not HAVE_WASMTIME)  # needs wasmtime-py
            for mode, extra in MODES.items()
        ]
        reference = {}
        with ThreadPoolExecutor(4) as pool:
            results = pool.map(lambda r: run_host(r[1], self.rust, fixture, r[3], r[4]), runs)
            for (kind, host, mode, _, extra), r in zip(runs, results):
                with self.subTest(plugin=plugin, kind=kind, host=host, mode=mode):
                    self.assertEqual(r.returncode, 0, r.stderr.decode(errors="replace"))
                    self.assertGreater(len(r.stdout), 0)
                    group = "depth" if "depth" in extra else "breadth"
                    reference.setdefault(group, r.stdout)
                    self.assertEqual(r.stdout, reference[group], "the dump differs from the first run's")
        self.assertTrue(len(dirs) >= 2, "need at least two plugin kinds to compare")


def _add(plugin, lib, module, fixture, extra=()):
    def test(self):
        self.check_pair(plugin, lib, module, fixture, extra)

    setattr(TwoHosts, "test_%s_%s" % (plugin, os.path.basename(fixture).replace(".", "_").replace("-", "_")), test)


for _pair in PAIRS:
    _add(*_pair)


class ReaderStops(unittest.TestCase):
    """A reader that stops early (pparse ... | head) ends either host quietly and successfully (yannt-4len)."""

    def test_every_output(self):
        rust = rust_binary()
        if rust is None:
            self.skipTest("the Rust host cannot be built here")
        with tempfile.TemporaryDirectory() as tmp:
            d = plugin_dirs(tmp, "protobuf", "pparse_plugin_protobuf", None).get("native")
            if d is None:
                self.skipTest("needs the protobuf plugin")
            fixture = os.path.join(FIXTURES, "saved_model.pb")  # its dump is about 1 MB, more than a pipe holds
            env = dict(os.environ, PYTHONPATH=os.path.abspath(PYDIR))
            env.pop("PPARSE_PLUGINS", None)
            for host in ([rust], [sys.executable, "-m", "thirdparty.pparse"]):
                for extra in (["--dump", "diag"], ["--dump", "xml"], ["--dump", "bin"]):
                    with self.subTest(host=host[-1], extra=extra):
                        p = subprocess.Popen(host + ["parse", fixture, "--plugins", d] + extra, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
                        p.stdout.read(100)
                        p.stdout.close()
                        err = p.stderr.read()
                        p.stderr.close()
                        self.assertEqual((p.wait(), err), (0, b""))

if __name__ == "__main__":
    unittest.main()
