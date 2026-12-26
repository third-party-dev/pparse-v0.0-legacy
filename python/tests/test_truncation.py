"""The truncation suite on the Python host (see rust/pparse-host/tests/truncation.rs for the rules):
every parser on every prefix of every fixture (a sample plus every structure boundary for big ones),
prefix stable, exactly positioned, monotone, and free of crashes. Native plugins from the release build.

Adding a fixture is one line in ``CASES``: (parser, fixture, every-prefix limit, boundary step).
"""

import os
import unittest

import shutil
import tempfile

from tests.test_loaders import TARGET
from thirdparty.pparse import cbor
from thirdparty.pparse.discovery import Discovery
from thirdparty.pparse.driver import DONE, Config, Driver
from thirdparty.pparse.scanner import ScanPolicy
from thirdparty.pparse.sources import SourceSet
from thirdparty.pparse.store import Store

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "fixtures")

CASES = [
    ("json", "mixed.json", 4096, 0),
    ("json", "duplicates.json", 4096, 0),
    ("json", "nested.json", 4096, 0),
    ("safetensors", "model.safetensors", 4096, 0),
    ("gzip", "single.gz", 4096, 0),
    ("gzip", "multi.gz", 4096, 0),
    ("gzip", "weights.tar.gz", 4096, 0),
    ("stream", "text.sz", 4096, 0),
    ("stream", "text.bz2", 4096, 0),
    ("stream", "text.lz4", 4096, 0),
    ("stream", "text.xz", 4096, 0),
    ("stream", "text.lzma", 4096, 0),
    ("stream", "text.zlib", 4096, 0),
    ("tf_table", "bundle.index", 4096, 0),
    ("litertlm", "sections.litertlm", 0, 997),
    ("circle", "classic.circle", 128, 7),
    ("circle", "modern.circle", 128, 7),
    ("armnn", "small.armnn", 128, 7),
    ("kann", "tiny.kgraph", 128, 7),
    ("mnn", "tiny.mnn", 128, 7),
    ("tosa", "conv2d.tosa", 128, 7),
    ("tosa-v0", "fc_v0.80.tosa", 128, 7),
    ("jax-export", "float32.jax", 128, 7),
    ("tfrecord", "records.tfrecord", 4096, 0),
    ("tfrecord", "events.out.tfevents.1700000000.host", 0, 151),
    ("tf_table", "sliced.ckpt", 4096, 0),
    ("ocdbt", "ocdbt/manifest.ocdbt", 4096, 0),
    ("nnr", "parts.nnc", 4096, 0),
    ("zarr", "zarr/zarr.json", 4096, 0),
    ("msgpack", "state.msgpack", 4096, 0),
    ("sevenzip", "files.7z", 4096, 0),
    ("sevenzip", "ppmd.7z", 4096, 0),
    ("rar", "rar5_odd.rar", 4096, 0),
    ("rar", "rar4_odd.rar", 4096, 0),
    ("rar", "rar5.rar", 300, 512),
    ("rar", "rar4.rar", 300, 512),
    ("tar", "ustar.tar", 600, 512),
    ("tar", "gnu.tar", 600, 512),
    ("tar", "pax.tar", 600, 512),
    ("tar", "weights.tar", 600, 512),
    ("pickle", "sample-p0.pkl", 2000, 0),
    ("pickle", "sample-p2.pkl", 2000, 0),
    ("pickle", "sample-p4.pkl", 2000, 0),
    ("zip", "stored.zip", 4096, 0),
    ("zip", "deflated.zip", 4096, 0),
    ("zip", "descriptor.zip", 4096, 0),
    ("zip", "zip64.zip", 4096, 0),
    ("zip", "methods.zip", 4096, 0),
    ("zip", "sample.npz", 4096, 0),
    ("pytorch", "torch.pt", 2000, 0),
    ("pytorch", "torch-sd.pt", 2000, 0),
    ("pytorch", "torch-legacy.pt", 2000, 0),
    ("tflite", "tiny.tflite", 2000, 0),
    ("tflite", "external.tflite", 2000, 0),
    ("tflite", "metadata.tflite", 2000, 0),
    ("gguf", "plain.gguf", 4096, 0),
    ("gguf", "big-endian.gguf", 4096, 0),
    ("gguf", "v1.gguf", 4096, 0),
    ("numpy", "matrix.npy", 4096, 0),
    ("numpy", "records.npy", 4096, 0),
    ("numpy", "objects.npy", 4096, 0),
    ("onnx", "plain.onnx", 4096, 0),
    ("onnx", "external.onnx", 4096, 0),
    ("paddle", "paddle.pdmodel", 0, 251),
    ("caffe", "caffe-old.caffemodel", 4096, 0),
    ("caffe", "caffe.prototxt", 4096, 0),
    ("caffe2", "caffe2/init_net.pb", 4096, 0),
    ("protobuf", "config.pbtxt", 4096, 0),
    ("mlnet", "mlnet/data.idv", 1024, 0),
    ("mlnet", "mlnet/schema.idv", 292, 0),
    ("mlnet", "mlnet/predict.key", 372, 0),
    ("mlnet", "mlnet/termxf.key", 366, 0),
    ("mlnet", "mlnet/concat.key", 378, 0),
    ("mlnet", "mlnet/terms.key", 370, 0),
    ("mlnet", "mlnet/onnx.key", 378, 0),
    ("mlnet", "mlnet/loader.key", 403, 0),
    ("mlnet", "mlnet/scaler.key", 408, 0),
    ("mlnet", "mlnet/pixels.key", 410, 0),
    ("mlnet", "mlnet/normalizer.key", 424, 0),
    ("mlnet", "mlnet/affine_sparse.key", 332, 0),
    ("mlnet", "mlnet/affine.key", 340, 0),
    ("mlnet", "mlnet/tweedie.key", 457, 0),
    ("mlnet", "mlnet/forest.key", 579, 0),
    ("mlnet", "mlnet/multiclass.key", 364, 0),
    ("mlnet", "mlnet/legacy.key", 269, 0),
    ("mlnet", "mlnet/sparse.key", 332, 0),
    ("mlnet", "mlnet/linear.key", 324, 0),
    ("mlnet", "mlnet/copy.key", 328, 0),
    ("mlnet", "mlnet/chain.key", 304, 0),
    ("catboost", "catboost/lossguide.cbm", 1024, 0),
    ("catboost", "catboost/multiclass.cbm", 1024, 0),
    ("catboost", "catboost/regression.cbm", 1024, 0),
    ("catboost", "catboost/categorical.cbm", 1024, 0),
    ("lightgbm", "lightgbm/regression.txt", 512, 0),
    ("lightgbm", "lightgbm/multiclass.txt", 512, 0),
    ("lightgbm", "lightgbm/categorical.txt", 512, 0),
    ("lightgbm", "lightgbm/linear.txt", 512, 0),
    ("xgboost", "xgboost/multiclass.model", 2207, 0),
    ("xgboost", "xgboost/gblinear.model", 508, 0),
    ("xgboost", "xgboost/dart.model", 1732, 0),
    ("xgboost", "xgboost/gbtree.model", 1310, 0),
    ("imgdnn", "imgdnn/tiny.params", 135, 0),
    ("imgdnn", "imgdnn/tiny.json", 828, 0),
    ("vnnmodel", "vnnmodel/one.vnnmodel", 993, 0),
    ("vnnmodel", "vnnmodel/layers.vnnmodel", 3716, 0),
    ("snapml", "snapml/model.dnn", 191, 0),
    ("snapml", "snapml/legacy.dnn", 161, 0),
    ("cambricon", "cambricon/old.cambricon", 1862, 0),
    ("cambricon", "cambricon/kernels.cambricon", 1428, 0),
    ("cambricon", "cambricon/binary.cambricon", 1898, 0),
    ("cambricon", "cambricon/text.cambricon", 938, 0),
    ("tensorrt", "tensorrt/payload-ef.engine", 660, 0),
    ("tensorrt", "tensorrt/payload.engine", 684, 0),
    ("tensorrt", "tensorrt/tagged-modern.engine", 1060, 0),
    ("tensorrt", "tensorrt/tagged.trt", 1483, 0),
    ("tensorrt", "tensorrt/unknown.plan", 14, 0),
    ("tensorrt", "tensorrt/sections.plan", 156, 0),
    ("tensorrt", "tensorrt/modern.engine", 723, 0),
    ("tensorrt", "tensorrt/raw60.trt", 33, 0),
    ("tensorrt", "tensorrt/raw0.trt", 33, 0),
    ("hef", "hailo/graph.hef", 230, 0),
    ("om", "om/camera.om", 250, 0),
    ("om", "om/encrypted.om", 500, 13),
    ("om", "om/narrow.om", 1106, 0),
    ("om", "om/model.om", 1157, 0),
    ("samsung_nnc", "nnc/v28.ncp", 1112, 0),
    ("samsung_nnc", "nnc/v27.ncp", 860, 0),
    ("samsung_nnc", "nnc/v29.nnc", 300, 307),
    ("samsung_nnc", "nnc/v28.nnc", 300, 211),
    ("ennc", "nnc/v27.nnc", 300, 31),
    ("qnn", "qnn/wrapped.bin", 336, 0),
    ("qnn", "qnn/context.bin", 80, 0),
    ("hef", "hailo/v3.hef", 200, 331),
    ("hef", "hailo/v2.hef", 75, 0),
    ("hef", "hailo/v1.hef", 59, 0),
    ("hef", "hailo/v0.hef", 51, 0),
    ("xmodel", "xmodel/model.xmodel", 151, 0),
    ("espdl", "espdl/pdl3.espdl", 200, 97),
    ("espdl", "espdl/pdl2.espdl", 200, 97),
    ("espdl", "espdl/gemm_c.espdl", 400, 29),
    ("kmodel", "kmodel/v7.kmodel", 248, 0),
    ("kmodel", "kmodel/v6.kmodel", 200, 0),
    ("kmodel", "kmodel/v5.kmodel", 264, 0),
    ("kmodel", "kmodel/v4.kmodel", 228, 0),
    ("kmodel", "kmodel/v3.kmodel", 128, 0),
    ("rknn", "rknn/commands.rknn", 1048, 3),
    ("rknn", "rknn/rv1106.rknn", 606, 0),
    ("rknn", "rknn/custom.rknn", 226, 0),
    ("rknn", "rknn/legacy.rknn", 149, 0),
    ("rknn", "rknn/tiny.rknn", 681, 0),
    ("pickle", "lasagne/net.joblib", 1100, 0),
    ("nd4j", "dl4j/CustomLayerExample_Output_100b6_double.bin", 400, 0),
    ("bigdl_weights", "bigdl/weight", 200, 0),
    ("bigdl", "bigdl/model.bigdl", 300, 0),
    ("nnabla", "nnabla/parameter.protobuf", 100, 0),
    ("nnabla", "nnabla/network.nntxt", 500, 7),
    ("nnb", "nnabla/functions.nnb", 700, 7),
    ("nnb", "nnabla/int16.nnb", 700, 0),
    ("nnb", "nnabla/model.nnb", 700, 0),
    ("espresso", "espresso/model.espresso.weights", 200, 0),
    ("tvm", "tvm/constant.ro", 400, 0),
    ("tvm", "tvm/modern.params", 200, 0),
    ("tvm", "tvm/legacy.params", 200, 0),
    ("dot", "dot/undirected.gv", 100, 0),
    ("dot", "dot/grammar.dot", 700, 0),
    ("dot", "dot/onnx.dot", 700, 7),
    ("dot", "dot/fx.dot", 1200, 7),
    ("cuda_fatbin", "cuda_fatbin/tiny.fatbin", 4096, 0),
    ("macho", "macho/universal.dylib", 4096, 0),
    ("macho", "macho/tiny_be32.dylib", 4096, 0),
    ("macho", "macho/tiny.dylib", 4096, 0),
    ("pe", "pe/tiny32.dll", 4096, 0),
    ("pe", "pe/tiny.dll", 4096, 0),
    ("elf", "elf/gpu.so", 4096, 0),
    ("elf", "elf/extended.so", 4096, 0),
    ("elf", "elf/sectionless.so", 4096, 0),
    ("elf", "elf/tiny_be32.o", 4096, 0),
    ("elf", "elf/tiny.so", 4096, 0),
    ("java", "java/jdk.ser", 4096, 0),
    ("java", "java/handles.ser", 4096, 0),
    ("java", "java/custom.ser", 4096, 0),
    ("java", "java/external.ser", 4096, 0),
    ("java", "java/fields.ser", 4096, 0),
    ("ubjson", "ubjson/types.ubj", 4096, 0),
    ("bson", "bson/types.bson", 1024, 5),
    ("megengine", "megengine/tiny.mge", 4096, 0),
    ("uff", "uff/tiny.pbtxt", 4096, 0),
    ("uff", "uff/tiny.uff", 4096, 0),
    ("nnef", "nnef/weights/w.dat", 4096, 0),
    ("nnef", "nnef/graph.quant", 4096, 0),
    ("nnef", "nnef/graph.nnef", 4096, 0),
    ("cntk-v2", "cntk/tiny_v2.model", 4096, 0),
    ("cntk", "cntk/tiny_v1.cmf", 4096, 0),
    ("torch7", "torch7/gmodule.t7", 4096, 0),
    ("torch7", "torch7/tiny_ascii.t7", 4096, 0),
    ("torch7", "torch7/tiny.t7", 4096, 0),
    ("barracuda", "barracuda/half_v18.nn", 4096, 0),
    ("barracuda", "barracuda/tiny.nn", 4096, 0),
    ("mxnet", "mxnet/scalar-v3.params", 4096, 0),
    ("mxnet", "mxnet/dense-v1.params", 4096, 0),
    ("mxnet", "mxnet/tiny-0000.params", 4096, 0),
    ("mediapipe-graph", "mediapipe/graph.pbtxt", 4096, 0),
    ("mediapipe-graph", "mediapipe/graph.binarypb", 4096, 0),
    ("mslite", "mslite/msl2.ms", 128, 7),
    ("mslite-1", "mslite/msl1.ms", 128, 7),
    ("mindir", "mindir/tiny.mindir", 4096, 0),
    ("tengine", "tengine/tiny.tmfile", 4096, 0),
    ("tnn", "tnn/packed.tnnmodel", 4096, 0),
    ("tnn", "tnn/packed.tnnproto", 4096, 0),
    ("ncnn", "ncnn/tiny.param.bin", 4096, 0),
    ("ncnn", "ncnn/tiny.param", 4096, 0),
    ("transformers", "transformers/config.json", 4096, 0),
    ("executorch", "executorch/segment.pte", 128, 7),
    ("executorch", "executorch/graph.pte", 128, 7),
    ("flat-tensor", "executorch/data.ptd", 128, 7),
    ("mlpackage", "coreml/program.mlpackage/Manifest.json", 4096, 0),
    ("mil_blob", "coreml/program.mlpackage/Data/com.apple.CoreML/weights/weight.bin", 4096, 0),
    ("coreml", "coreml/program.mlpackage/Data/com.apple.CoreML/model.mlmodel", 4096, 0),
    ("coreml", "coreml/network.mlmodel", 4096, 0),
    ("caffe", "caffe.caffemodel", 4096, 0),
    ("xml", "every.xml", 4096, 0),
    ("openvino", "openvino/mlp.xml", 0, 61),
    ("paddle_params", "paddle.pdiparams", 4096, 0),
    ("paddle_lite", "paddle-v1.nb", 64, 41),
    ("paddle_lite", "paddle-v2.nb", 64, 41),
    ("mlir", "mlir-resource-v6.mlirbc", 64, 0),
    ("mlir", "mlir-vhlo.mlirbc", 64, 0),
    ("tf-graph", "frozen.pb", 64, 41),
    ("tf-meta-graph", "model.ckpt.meta", 64, 61),
    ("tf-saved-model", "saved_model.pb", 0, 701),
    ("hdf5", "compact.h5", 4096, 0),
    ("hdf5", "userblock.h5", 4096, 0),
    ("hdf5", "earliest.h5", 4096, 512),
    ("hdf5", "new-latest.h5", 4096, 1024),
    ("keras", "bf16.keras", 4096, 128),
    ("keras", "seq-legacy.h5", 4096, 256),
    ("keras", "shard_00000.weights.h5", 4096, 128),
]

#: Profiles of the protobuf plugin.
MESSAGES = ("snapml", "xmodel", "bigdl", "nnabla", "cntk-v2", "uff", "mediapipe-graph", "mindir", "coreml", "protobuf", "onnx", "paddle", "caffe", "caffe2", "tf-graph", "tf-meta-graph", "tf-saved-model")
#: Profiles of the flatbuffers plugin.
TABLES = ("ennc", "mslite-1", "mslite", "executorch", "flat-tensor", "tflite", "circle", "armnn", "kann", "mnn", "tosa", "tosa-v0", "jax-export")
PLUGINS = ["json", "mlnet", "catboost", "xgboost", "lightgbm", "imgdnn", "vnnmodel", "cambricon", "tensorrt", "om", "samsung_nnc", "qnn", "hef", "espdl", "kmodel", "rknn", "nd4j", "bigdl_weights", "nnb", "espresso", "tvm", "dot", "cuda_fatbin", "macho", "pe", "elf", "flexbuffers", "java", "ubjson", "bson", "nnef", "megengine", "cntk", "torch7", "barracuda", "darknet", "mxnet", "bytes", "dlc", "tengine", "tnn", "ncnn", "mil_blob", "xml", "nnr", "deepcabac", "safetensors", "deflate", "snappy", "latin1", "bzip2", "lz4", "lzma", "ppmd", "rar", "sevenzip", "stream", "unrar", "tf_table", "tfrecord", "litertlm", "paddle_lite", "paddle_params", "mlir", "ocdbt", "msgpack", "zarr", "zstd", "gzip", "tar", "flatbuffers", "zip", "pickle", "pytorch", "gguf", "numpy", "protobuf", "hdf5", "keras"]


_REG = {}


def registry():
    """The plugins of the release build, in one directory (copied: discovery wants ``<id>.so``)."""
    if "r" not in _REG:
        _REG["tmp"] = tempfile.TemporaryDirectory(prefix="trunc-plugins-")  # deleted when the process ends
        d = _REG["tmp"].name
        for p in PLUGINS:
            shutil.copy(os.path.join(TARGET, "release", "libpparse_plugin_%s.so" % p), os.path.join(d, p + ".so"))
        for name in os.listdir(os.path.join(FIXTURES, "..", "bundles")):
            shutil.copy(os.path.join(FIXTURES, "..", "bundles", name), os.path.join(d, name))
        _REG["d"] = d
        _REG["r"] = Discovery().add_directory(d).scan()
    return _REG["r"]


class N:
    __slots__ = ("kind", "span", "value", "items", "cut", "loaded", "children")


def count(n):
    return 1 + sum(map(count, n.children))


def tree(store, n):
    v = store.node(n)
    t = N()
    t.kind, t.span, t.value = v.kind, v.span, repr(v.value)
    # The items of a vector: the numbers of a repeated field.
    t.items = [repr(x) for x in v.value] if v.kind == "vector" and isinstance(v.value, list) else None
    t.cut = v.failed or v.truncated or bool(store.errors(n))
    t.loaded = v.loaded
    t.children = [tree(store, c) for c in store.children(n)]
    return t


def parse(parser, data):
    reg = registry()
    plugins, failed = reg.plugin_set()
    assert not failed, failed
    scanner = reg.scanner()
    store = Store()
    sources = SourceSet()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t")
        with open(path, "wb") as f:
            f.write(data)
        src = sources.add_file(store, path)
        driver = Driver(store, plugins, sources, ScanPolicy(), Config())
        m = scanner.match_for(parser)
        profile = reg.profile(m.name)
        data_file = profile.data_file if profile else None

        def bundle_file(_name):
            with open(data_file, "rb") as bf:
                return bf.read()

        root, state = scanner.open(driver, m, cbor.Span(src, 0, len(data)), bundle_file)
        return tree(store, root), state


def is_prefix(p, f, path, nested=False):
    """``nested``: the root of a parse that was opened with no length but the rest of the file, under a node with no span."""
    # What an HDF5 object is, is not known before its header is there.
    if p.loaded and f.loaded and p.kind != f.kind and not (p.cut and p.kind == "unread"):
        return "%s: kind %s vs %s" % (path, p.kind, f.kind)
    if not p.loaded and f.loaded:
        if p.span != f.span and not p.cut:
            return "%s: unloaded node span" % path
        return None
    if not p.cut:
        grows = (path == "root" or nested) and p.span and f.span and p.span.offset == f.span.offset and p.span.length <= f.span.length
        if p.span != f.span and not grows:
            return "%s: span %s vs %s" % (path, p.span, f.span)
        if p.value != f.value and not (path == "root" and len(p.children) < len(f.children)):
            return "%s: value differs" % path
    if len(p.children) > len(f.children):
        return "%s: %d children vs %d" % (path, len(p.children), len(f.children))
    for i, (a, b) in enumerate(zip(p.children, f.children)):
        e = is_prefix(a, b, "%s/%d" % (path, i), p.span is None and a.kind == "node")
        if e:
            return e
    return None


def fewer_numbers(p, f):
    """A vector of ``p`` whose numbers are the first of those of the same vector in ``f`` is taken as that one."""
    if p.items is not None and f.items is not None and p.kind == f.kind and f.items[: len(p.items)] == p.items:
        p.value, p.items = f.value, f.items
    for a, b in zip(p.children, f.children):
        fewer_numbers(a, b)


def max_end(n, source):
    ends = [n.span.offset + n.span.length] if n.span is not None and n.span.source == source else [0]
    return max(ends + [max_end(c, source) for c in n.children])


def any_cut(n):
    """A random access format cannot know it is whole from its root: it is whole when no node is cut."""
    return n.cut or any(any_cut(c) for c in n.children)


def spans_inside(n, source, limit, path):
    if n.kind not in ("tensor", "chunk") and n.span is not None and n.span.source == source and n.span.offset + n.span.length > limit:
        return "%s: span reaches past %d" % (path, limit)
    for i, c in enumerate(n.children):
        e = spans_inside(c, source, limit, "%s/%d" % (path, i))
        if e:
            return e
    return None


PAGE = 4096


def cuts(n, every, step):
    """The prefixes a case runs (the same in truncation.rs): every one up to ``every`` bytes. Beyond that about 400
    spread over the file, each page boundary (4096 bytes, where hosts read in blocks) and a byte either side of it, and
    the boundaries of the case's own structures (multiples of ``step``) with a byte either side."""
    v = set(range(n + 1)) if n <= every else set(range(0, n + 1, max(n // 400, 1)))
    if n > every:
        for k in range(PAGE, n + 1, PAGE):
            v |= {k - 1, k, min(k + 1, n)}
    if step:
        for k in range(0, n + 1, step):
            v |= {max(k - 1, 0), k, min(k + 1, n)}
    v.add(n)
    return sorted(v)


@unittest.skipUnless(os.path.exists(os.path.join(TARGET, "release", "libpparse_plugin_tar.so")), "needs the release builds of the plugins")
class Truncation(unittest.TestCase):
    def check(self, parser, fixture, every, step):
        with open(os.path.join(FIXTURES, fixture), "rb") as f:
            data = f.read()
        whole, _ = parse(parser, data)
        used = whole.span.length if whole.span else len(data)
        if parser == "tar" and whole.children and whole.children[-1].span:
            # The end-of-archive blocks are optional: the archive is whole after its last entry's padding.
            sp = whole.children[-1].span
            used = -(-(sp.offset + sp.length) // 512) * 512
        if parser in TABLES:
            # Alignment padding may follow the last thing the tree names.
            used = max(max_end(c, 1) for c in whole.children)
        if parser == "json" or parser == "imgdnn" and data[13:14] == b"{":  # an IMGDNN file can be a header and JSON
            used = len(data[:used].rstrip())
        last = None
        for cut in cuts(len(data), every, step):
            ctx = "%s %s prefix %d/%d" % (parser, fixture, cut, len(data))
            p, state = parse(parser, data[:cut])
            if parser == "stream" and state == DONE and not p.cut:
                self.assertIn(cut, (10, len(data)), ctx)  # a file may end between two chunks
                continue
            e = spans_inside(p, 1, cut, "root")
            self.assertIsNone(e, "%s: %s" % (ctx, e))
            if parser in MESSAGES:  # a message may end after any of its fields: its span is what there is
                for a, b in zip(p.children, whole.children):
                    a.span = b.span if a.span.offset == 0 and a.span.length == cut else a.span
                # And after any of the numbers of a repeated field stored one by one: their vector may have fewer (yannt-zhem).
                fewer_numbers(p, whole)
            e = is_prefix(p, whole, "root")
            self.assertIsNone(e, "%s: not a prefix of the whole tree: %s" % (ctx, e))
            if cut < used:
                clean = (not p.cut) and p.span is not None and p.span.length <= cut and len(p.children) < len(whole.children)
                random_access_cut = parser in (*TABLES, "litertlm", "paddle_lite", "imgdnn", *MESSAGES) and any_cut(p)
                if parser in MESSAGES and p.children:  # a message can end after any of its fields
                    clean = count(p) < count(whole)
                self.assertTrue(p.cut or state != DONE or clean or random_access_cut, "%s: the root looks complete" % ctx)
            else:
                self.assertEqual(p.value, whole.value, ctx)
                self.assertEqual(len(p.children), len(whole.children), ctx)
            if last is not None:
                e = is_prefix(last[1], p, "root")
                self.assertIsNone(e, "%s: the tree of prefix %d is not a prefix of this one: %s" % (ctx, last[0], e))
            last = (cut, p)

    def test_empty_prefix_is_never_a_complete_file(self):
        for parser, fixture, _, _ in CASES:
            if parser == "tfrecord":  # which can have no records
                continue
            p, state = parse(parser, b"")
            self.assertTrue(p.cut or state != DONE, "%s: an empty file cannot be a complete %s" % (parser, fixture))


def _add(case):
    def test(self):
        self.check(*case)

    setattr(Truncation, "test_%s_%s" % (case[0], case[1].replace(".", "_").replace("-", "_")), test)


for _c in CASES:
    _add(_c)

if __name__ == "__main__":
    unittest.main()
