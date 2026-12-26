"""Identification with the plugins' own probe steps (spec/identification.md): every kind of file is given to
the parser that knows it, no parser is named, and both hosts pick the same one. Also what a host does with a
probe that breaks the rules."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

from tests.test_loaders import TARGET
from tests.test_truncation import FIXTURES, registry
from tests.test_two_host import PYDIR, rust_binary
from thirdparty.pparse import cbor, msg
from thirdparty.pparse.discovery import Discovery
from thirdparty.pparse.driver import NoSources, Plugins, Trap
from thirdparty.pparse.probe import PROBE_BYTES, PROBE_STEPS, PluginProber
from thirdparty.pparse.scanner import Entry, FixedChoice, Sample
from thirdparty.pparse.sources import SourceSet
from thirdparty.pparse.store import Store

FIXTURE_PARSERS = {
    "torch.pt": "pytorch", "torch-sd.pt": "pytorch", "torch-ckpt.pt": "pytorch", "torch-module.pt": "pytorch", "torch-v3.pt": "pytorch",
    "torch-legacy.pt": "pytorch", "sample-p0.pkl": "pickle", "sample-p4.pkl": "pickle",
    "stored.zip": "zip", "deflated.zip": "zip", "descriptor.zip": "zip", "zip64.zip": "zip", "sample.npz": "npz",
    "model.safetensors": "safetensors", "model.safetensors.index.json": "safetensors_index",
    "mixed.json": "json", "nested.json": "json", "weights.tar": "tar", "weights.tar.gz": "gzip", "tiny.tflite": "tflite", "external.tflite": "tflite",
    **dict.fromkeys(("compact.h5", "new-latest.h5", "userblock.h5", "dense-v110.h5"), "hdf5"),
    # earliest.h5 has a copy of the weights that Keras writes.
    **dict.fromkeys(("earliest.h5", "seq.keras", "func.keras", "bf16.keras", "seq-legacy.h5", "shard_00000.weights.h5", "shard.weights.json"), "keras"),
    "paddle.pdmodel": "paddle", "paddle.pdiparams": "paddle_params", "paddle-pir.pdiparams": "paddle_params", "paddle-pir.json": "json",
    **dict.fromkeys(("paddle-p2.pdparams", "paddle-p4.pdparams", "paddle.pdopt"), "pickle"), "paddle-v1.nb": "paddle_lite", "paddle-v2.nb": "paddle_lite",
    **dict.fromkeys(("mlir-%s.mlirbc" % f for f in ("empty-v0", "func-v1", "func-v4", "func-v6", "dense-v4", "dense-v6", "resource-v3", "resource-v6", "unregistered-v6", "locs-v6", "vhlo")), "mlir"),
    "audio.litertlm": "litertlm", "classic.circle": "circle", "modern.circle": "circle", "small.armnn": "armnn", "tiny.kgraph": "kann", "tiny.mnn": "mnn", "conv2d.tosa": "tosa", "fc_v0.80.tosa": "tosa-v0", "float32.jax": "jax-export",
    "records.tfrecord": "tfrecord", "events.out.tfevents.1700000000.host": "tfrecord",
    "frozen.pb": "tf-graph", "model.ckpt.meta": "tf-meta-graph", "saved_model.pb": "tf-saved-model",
    "every.xml": "xml", "openvino/mlp.xml": "openvino", "openvino/branch.xml": "openvino",
    "coreml/network.mlmodel": "coreml",
    "coreml/program.mlpackage/Data/com.apple.CoreML/model.mlmodel": "coreml",
    "coreml/program.mlpackage/Data/com.apple.CoreML/weights/weight.bin": "mil_blob",
    "coreml/program.mlpackage/Manifest.json": "mlpackage",
    "executorch/graph.pte": "executorch",
    "executorch/inline.pte": "executorch",
    "executorch/segment.pte": "executorch",
    "executorch/delegate.pte": "executorch",
    "executorch/data.ptd": "flat-tensor",
    "transformers/config.json": "transformers",
    "transformers/pytorch_model.bin.index.json": "transformers",
    "ncnn/tiny.param": "ncnn",
    "ncnn/tiny.param.bin": "ncnn",
    "tnn/packed.tnnproto": "tnn",
    "tnn/packed.tnnmodel": "tnn",
    "tengine/tiny.tmfile": "tengine",
    "mindir/tiny.mindir": "mindir",
    "mslite/msl1.ms": "mslite-1",
    "mslite/msl2.ms": "mslite",
    "mslite/msl2_v13.ms": "mslite",
    "mediapipe/graph.binarypb": "mediapipe-graph",
    "mediapipe/graph.pbtxt": "mediapipe-graph",
    "dlc/model": "dlc",
    "dlc/v3.dlc": "zip",
    "dlc/v4.dlc": "zip",
    "dlc/nr64.dlc": "zip",
    "mxnet/tiny-0000.params": "mxnet",
    "mxnet/dense-v1.params": "mxnet",
    "mxnet/scalar-v3.params": "mxnet",
    "mxnet/tiny-symbol.json": "mxnet-symbol",
    "darknet/net.cfg": "darknet",
    "darknet/net.weights": "darknet",
    "darknet/conv.cfg": "darknet",
    "darknet/conv.weights": "darknet",
    "darknet/conn.cfg": "darknet",
    "darknet/conn.weights": "darknet",
    "barracuda/tiny.nn": "barracuda",
    "barracuda/half_v18.nn": "barracuda",
    "torch7/tiny.t7": "torch7",
    "torch7/tiny_ascii.t7": "torch7",
    "torch7/gmodule.t7": "torch7",
    "cntk/tiny_v1.cmf": "cntk",
    "cntk/tiny_v2.model": "cntk-v2",
    "megengine/tiny.mge": "megengine",
    "megengine/with_data.mge": "megengine",
    "megengine/tiny_packed.mge": "megengine",
    "nnef/graph.nnef": "nnef",
    "nnef/graph.quant": "nnef",
    "nnef/weights/w.dat": "nnef",
    "nnef/legacy.dat": "nnef",
    "uff/tiny.uff": "uff",
    "uff/tiny.pbtxt": "uff",
    "bson/types.bson": "bson",
    "ubjson/types.ubj": "ubjson",
    "java/fields.ser": "java",
    "java/external.ser": "java",
    "java/custom.ser": "java",
    "java/handles.ser": "java",
    "java/jdk.ser": "java",
    "elf/tiny.so": "elf",
    "elf/tiny_be32.o": "elf",
    "elf/sectionless.so": "elf",
    "elf/extended.so": "elf",
    "elf/gpu.so": "elf",
    "pe/tiny.dll": "pe",
    "pe/tiny32.dll": "pe",
    "macho/tiny.dylib": "macho",
    "macho/tiny_be32.dylib": "macho",
    "macho/universal.dylib": "macho",
    "cuda_fatbin/tiny.fatbin": "cuda_fatbin",
    "dot/fx.dot": "dot",
    "dot/onnx.dot": "dot",
    "dot/grammar.dot": "dot",
    "dot/undirected.gv": "dot",
    "tvm/legacy.params": "tvm",
    "tvm/modern.params": "tvm",
    "tvm/constant.ro": "tvm",
    "tvm/legacy.json": "tvm-graph",
    "tvm/cache/tensor-cache.json": "tvm-cache",
    "onednn/relu.json": "onednn",
    "onednn/rmsnorm.json": "onednn",
    "onednn/fusion.json": "onednn",
    "espresso/model.espresso.weights": "espresso",
    "espresso/model.espresso.net": "espresso-net",
    "espresso/model.espresso.shape": "espresso-shape",
    "nnabla/model.nnb": "nnb",
    "nnabla/int16.nnb": "nnb",
    "nnabla/sign.nnb": "nnb",
    "nnabla/functions.nnb": "nnb",
    "nnabla/network.nntxt": "nnabla",
    "nnabla/parameter.protobuf": "nnabla",
    "bigdl/model.bigdl": "bigdl",
    "bigdl/external.bigdl": "bigdl",
    "bigdl/weight": "bigdl_weights",
    "dl4j/CustomLayerExample_Output_100b6_double.bin": "nd4j",
    "lasagne/net-p2.pkl": "pickle",
    "lasagne/net-p4.pkl": "pickle",
    "lasagne/net.joblib": "pickle",
    "flux/modern.bson": "bson",
    "flux/aliases.bson": "bson",
    "flux/bits.bson": "bson",
    "flux/state.bson": "bson",
    "flax/orbax/_METADATA": "orbax",
    "rknn/tiny.rknn": "rknn",
    "rknn/shared.rknn": "rknn",
    "rknn/legacy.rknn": "rknn",
    "rknn/custom.rknn": "rknn",
    "rknn/rv1106.rknn": "rknn",
    "rknn/commands.rknn": "rknn",
    "kmodel/v3.kmodel": "kmodel",
    "kmodel/v4.kmodel": "kmodel",
    "kmodel/v5.kmodel": "kmodel",
    "kmodel/v6.kmodel": "kmodel",
    "kmodel/v7.kmodel": "kmodel",
    "espdl/gemm_c.espdl": "espdl",
    "espdl/gemm_p4.espdl": "espdl",
    "espdl/pdl2.espdl": "espdl",
    "espdl/pdl3.espdl": "espdl",
    "xmodel/model.xmodel": "xmodel",
    "hailo/v0.hef": "hef",
    "hailo/v1.hef": "hef",
    "hailo/v2.hef": "hef",
    "hailo/v3.hef": "hef",
    "hailo/tiny.har": "tar",
    "hailo/tiny.hn": "hailo-hn",
    "hailo/tiny.metadata.json": "hailo-manifest",
    "qnn/m_net.json": "qnn-net",
    "qnn/m.bin": "tar",
    "qnn/context.bin": "qnn",
    "qnn/wrapped.bin": "qnn",
    "acuity/model.json": "acuity",
    "xgboost/gbtree.json": "xgboost-json",
    "xgboost/dart.json": "xgboost-json",
    "xgboost/gbtree.ubj": "ubjson",
    "nnc/v27.nnc": "ennc",
    "nnc/v28.nnc": "samsung_nnc",
    "nnc/v29.nnc": "samsung_nnc",
    "nnc/v27.ncp": "samsung_nnc",
    "nnc/v28.ncp": "samsung_nnc",
    "om/model.om": "om",
    "om/narrow.om": "om",
    "om/encrypted.om": "om",
    "om/camera.om": "om",
    "hailo/graph.hef": "hef",
    "hailo/model.har": "tar",
    "tensorrt/raw0.trt": "tensorrt",
    "tensorrt/raw60.trt": "tensorrt",
    "tensorrt/modern.engine": "tensorrt",
    "tensorrt/sections.plan": "tensorrt",
    "tensorrt/unknown.plan": "tensorrt",
    "tensorrt/tagged.trt": "tensorrt",
    "tensorrt/tagged-modern.engine": "tensorrt",
    "tensorrt/payload.engine": "tensorrt",
    "tensorrt/payload-ef.engine": "tensorrt",
    "cambricon/text.cambricon": "cambricon",
    "cambricon/binary.cambricon": "cambricon",
    "cambricon/kernels.cambricon": "cambricon",
    "cambricon/old.cambricon": "cambricon",
    "snapml/model.dnn": "snapml",
    "snapml/legacy.dnn": "snapml",
    "vnnmodel/layers.vnnmodel": "vnnmodel",
    "vnnmodel/one.vnnmodel": "vnnmodel",
    "imgdnn/tiny.json": "imgdnn",
    "imgdnn/tiny.params": "imgdnn",
    "xgboost/gbtree.model": "xgboost",
    "xgboost/dart.model": "xgboost",
    "xgboost/gblinear.model": "xgboost",
    "xgboost/multiclass.model": "xgboost",
    "catboost/categorical.cbm": "catboost",
    "catboost/regression.cbm": "catboost",
    "catboost/multiclass.cbm": "catboost",
    "catboost/lossguide.cbm": "catboost",
    "lightgbm/regression.txt": "lightgbm",
    "lightgbm/multiclass.txt": "lightgbm",
    "lightgbm/categorical.txt": "lightgbm",
    "lightgbm/linear.txt": "lightgbm",
    "mlnet/chain.key": "mlnet",
    "mlnet/copy.key": "mlnet",
    "mlnet/linear.key": "mlnet",
    "mlnet/sparse.key": "mlnet",
    "mlnet/legacy.key": "mlnet",
    "mlnet/multiclass.key": "mlnet",
    "mlnet/forest.key": "mlnet",
    "mlnet/tweedie.key": "mlnet",
    "mlnet/affine.key": "mlnet",
    "mlnet/affine_sparse.key": "mlnet",
    "mlnet/normalizer.key": "mlnet",
    "mlnet/pixels.key": "mlnet",
    "mlnet/scaler.key": "mlnet",
    "mlnet/loader.key": "mlnet",
    "mlnet/onnx.key": "mlnet",
    "mlnet/terms.key": "mlnet",
    "mlnet/concat.key": "mlnet",
    "mlnet/termxf.key": "mlnet",
    "mlnet/predict.key": "mlnet",
    "mlnet/schema.idv": "mlnet",
    "mlnet/data.idv": "mlnet",
    "mlnet/model.zip": "zip",
    "config.pbtxt": "protobuf", "caffe.prototxt": "caffe", "caffe.caffemodel": "caffe", "caffe-old.caffemodel": "caffe", "caffe2/init_net.pb": "caffe2", "caffe2/predict_net.pb": "caffe2", "caffe2/predict_net.pbtxt": "caffe2",
    "plain.onnx": "onnx", "external.onnx": "onnx", "plain.gguf": "gguf", "big-endian.gguf": "gguf", "v1.gguf": "gguf", "matrix.npy": "numpy", "records.npy": "numpy", "objects.npy": "numpy",
}


def fixture(name):
    with open(os.path.join(FIXTURES, name), "rb") as f:
        return f.read()


def made(d):
    """{file name: expected parser} of files written to ``d``."""
    out = {}

    def add(name, data, parser):
        with open(os.path.join(d, name), "wb") as f:
            f.write(data)
        out[name] = parser

    def archive(name, members, parser):
        with zipfile.ZipFile(os.path.join(d, name), "w") as z:
            for m in members:
                z.writestr(m, b"x")
        out[name] = parser

    pt, st, tf = fixture("torch-sd.pt"), fixture("model.safetensors"), fixture("tiny.tflite")
    add("pytorch_model.bin", pt, "pytorch")
    add("prefixed.pt", b"PK\x03\x04" + b"junk" * 9 + pt, "pytorch")
    add("cut.pt", pt[: len(pt) // 2], "pytorch")
    archive("plain.pt", ["a.txt"], "zip")
    archive("lonely.pt", ["x/data.pkl"], "zip")
    # The directory is longer than what the probe reads of it; the end of it names the pickle.
    archive("many.pt", ["x/data/%d" % i for i in range(4000)] + ["x/data.pkl"], "zip")
    archive("many2.pt", ["x/data.pkl"] + ["x/data/%d" % i for i in range(4000)], "pytorch")
    npz = fixture("sample.npz")
    add("arrays.zip", npz, "npz")
    add("cut.npz", npz[:60], "npz")
    add("cut-npz.zip", npz[:60], "zip")
    add("empty.npz", b"PK\x05\x06" + bytes(18), "npz")
    archive("mixed.npz", ["a.npy", "b.txt"], "zip")
    add("weights.bin", st, "safetensors")
    add("cut.safetensors", st[:20], "safetensors")
    add("tiny.safetensors", st[:5], "safetensors")
    # A header length whose first byte is "{".
    head = b'{"__metadata__":{"k":"' + b"v" * (0x7B - 25) + b'"}}'
    self_len = len(head)
    assert self_len == 0x7B, self_len
    add("brace.safetensors", self_len.to_bytes(8, "little") + head, "safetensors")
    add("m.bin", tf, "tflite")
    # Nothing but their fields tells these apart.
    add("onnx.pb", fixture("plain.onnx"), "onnx")
    add("meta.pb", fixture("model.ckpt.meta"), "tf-meta-graph")
    add("x", fixture("events.out.tfevents.1700000000.host"), "tfrecord")
    add("a.tfrecord", b"", "tfrecord")
    # Files of Paddle often have names that say nothing, and other files have the name of Paddle Lite's.
    add("__model__", fixture("paddle.pdmodel"), "paddle")
    add("fc_0.w_0", fixture("paddle.pdiparams")[:110], "paddle_params")
    add("__params__", fixture("paddle.pdiparams"), "paddle_params")
    add("zeros", bytes(4096), None)
    add("openvx.nb", b"VPMN" + bytes(60), None)
    add("b.tfrecord", b"not a record at all", None)
    add("schema.pb", fixture("../bundles/onnx.pb"), None)
    add("pieces.pb", fixture("tokenizer.model"), None)
    add("wrong.onnx", tf, "tflite")
    add("text.onnx", b"ir_version: 8", None)
    add("wrong.tflite", tf[:4] + b"XXXX" + tf[8:], None)
    add("lines.json", b'{"a":1}\n{"b":2}\n', "json")
    add("bad.json", b"{oops}", "json")
    add("cut.json", b'{"a": [1,', "json")
    add("other.safetensors.index.json", b'{"a": 1}', "json")
    add("rtf.doc", b"{\\rtf1 hi}", None)
    add("ini.cfg", b"[section]\na=1\n", None)
    add("empty.pt", b"", None)
    return out


@unittest.skipUnless(os.path.exists(os.path.join(TARGET, "release", "libpparse_plugin_zip.so")), "needs the release plugins")
class Identify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="pparse-probe-")
        registry()
        from tests.test_truncation import _REG

        cls.plugins = os.path.join(cls.tmp, "plugins")
        shutil.copytree(_REG["d"], cls.plugins)
        shutil.copy(os.path.join(TARGET, "release", "libpparse_plugin_safetensors_index.so"), os.path.join(cls.plugins, "safetensors_index.so"))
        files = os.path.join(cls.tmp, "files")
        os.mkdir(files)
        cls.files = {os.path.join(files, n): p for n, p in made(files).items()}
        cls.files.update({os.path.join(FIXTURES, n): p for n, p in FIXTURE_PARSERS.items()})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def picked(self, cmd, path):
        env = dict(os.environ, PYTHONPATH=os.path.abspath(PYDIR))
        r = subprocess.run(cmd + ["parse", path, "--plugins", self.plugins, "--depth", "0", "-v"], capture_output=True, env=env)
        for line in r.stderr.decode(errors="replace").splitlines():
            if line.startswith("parser "):
                return line.split()[1]
        self.assertIn(b"no plugin identifies", r.stderr)
        return None

    def test_the_python_host(self):
        reg = Discovery().add_directory(self.plugins).scan()
        plugins, failed = reg.plugin_set()
        self.assertFalse(failed)
        scanner = reg.scanner()

        def bundle_file(entry):
            with open(reg.profile(entry.name).data_file, "rb") as f:
                return f.read()

        for path, parser in self.files.items():
            store, sources = Store(), SourceSet()
            sid = sources.add_file(store, path)
            span = cbor.Span(sid, 0, sources.length(sid))
            sample = Sample(os.path.basename(path), sources.read_up_to(cbor.Span(sid, 0, 512)))
            with self.subTest(sample.name):
                winners = scanner.identify(sample, PluginProber(plugins, sources.read_up_to, span, bundle_file))
                self.assertEqual([m.name for m in winners], [parser] if parser else [])
            sources.close()

    def test_the_python_command_line(self):
        for name, parser in {"torch-v3.pt": "pytorch", "stored.zip": "zip", "tiny.tflite": "tflite"}.items():
            self.assertEqual(self.picked([sys.executable, "-m", "thirdparty.pparse"], os.path.join(FIXTURES, name)), parser)

    def test_the_rust_host(self):
        rust = rust_binary()
        if rust is None:
            self.skipTest("the Rust host cannot be built here")
        for path, parser in self.files.items():
            with self.subTest(os.path.basename(path)):
                self.assertEqual(self.picked([rust], path), parser)


class Scripted(Plugins):
    """A plugin whose every step gives the next of some outputs (or calls it with the input)."""

    def __init__(self, *outputs):
        self.outputs, self.inputs = list(outputs), []

    def context(self, parser):
        return self

    def step(self, data):
        self.inputs.append(msg.INPUT.decode(data, cbor.DEFAULT_LIMITS))
        out = self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]
        if out is None:
            raise Trap()
        return msg.encode_output(out)


class Bytes(NoSources):
    def read_up_to(self, r):
        return bytes(i % 251 for i in range(r.offset, r.offset + r.length))


class Rules(unittest.TestCase):
    LENGTH = 1 << 30

    def ask(self, *outputs):
        self.plugin = Scripted(*outputs)
        entry = Entry("p", "p", FixedChoice.none(), (), (), "structure", (), msg.Full())
        prober = PluginProber(self.plugin, Bytes().read_up_to, cbor.Span(1, 0, self.LENGTH), lambda _: None)
        return prober.probe(entry, Sample("name.x", b""))

    @staticmethod
    def read(offset, length, source=1):
        return msg.Output(["probe", "name.x"], [], [msg.BytesReq(7, [msg.Range(source, offset, length)])], msg.Wait())

    @staticmethod
    def done(state, ops=(), live=False):
        return msg.Output(state, list(ops), [], msg.Done(0), live)

    def test_verdicts(self):
        for state, verdict in ((True, True), (False, False), (None, None), (1, None), ("yes", None)):
            self.assertIs(self.ask(self.done(state)), verdict)
        first = self.plugin.inputs[0]
        self.assertEqual((first.state, first.span.length, first.windows, first.replies), (["probe", "name.x"], self.LENGTH, [], []))

    def test_a_read_is_answered_in_the_next_step_only(self):
        self.assertIs(self.ask(self.read(10, 4), self.read(20, 2), self.done(True)), True)
        got = [[(w.request, w.range.offset, bytes(w.data)) for w in i.windows] for i in self.plugin.inputs]
        self.assertEqual(got, [[], [(7, 10, bytes([10, 11, 12, 13]))], [(7, 20, bytes([20, 21]))]])

    def test_anything_else_is_no_answer(self):
        op = msg.SetOp(msg.SelfNode(), [], 1)
        scan = msg.Output(None, [], [msg.ScanReq(1, b"x", msg.Range(1, 0, 9))], msg.Wait())
        for name, out in {
            "trap": None,
            "failed": msg.Output(None, [], [], msg.Failed(msg.StepError("internal", "unknown state"))),
            "again": msg.Output(None, [], [], msg.Again()),
            "ops": self.done(True, [op]),
            "live": self.done(None, live=True),
            "another request": scan,
            "another source": self.read(0, 1, source=2),
            "past the end": self.read(self.LENGTH - 1, 2),
            "too much": self.read(0, PROBE_BYTES + 1),
            "forever": self.read(0, 1),
        }.items():
            with self.subTest(name):
                self.assertIsNone(self.ask(out, self.done(True)) if name != "forever" else self.ask(out))
        self.assertEqual(len(self.plugin.inputs), PROBE_STEPS)

    def test_the_byte_limit_is_for_the_whole_probe(self):
        half = PROBE_BYTES // 2
        self.assertIs(self.ask(self.read(0, half), self.read(0, half), self.done(True)), True)
        self.assertIsNone(self.ask(self.read(0, half), self.read(0, half + 1), self.done(True)))


if __name__ == "__main__":
    unittest.main()
