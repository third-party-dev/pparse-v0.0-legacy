#!/usr/bin/env python3
"""Compiles the schemas under schemas/ and writes schema bundles (spec/cddl/manifest.cddl) into
packages/ppnxt/bundles/: .fbs into .bfbs with flatc, .proto into a FileDescriptorSet with protoc.
Reproducible: same compilers, same bytes.

    python3 make_bundles.py [--check]     (--check fails if the committed bundles differ)

The compiler's version is recorded in each bundle's ``version`` ("<revision>.flatc-<flatc version>"). A
descriptor set also names the message a file holds, in a field that protobuf readers skip
(rust/pparse-protodesc). Needs ``flatc`` and ``protoc`` on the PATH and the Python host (python/thirdparty/pparse) for the CBOR encoding.
"""
import hashlib
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "bundles")
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))

from thirdparty.pparse import msg  # noqa: E402

PLUGIN_VERSION = "0.1.0"
REVISION = "1"
ROOT_FIELD = (1 << 29) - 1
#: What the protobuf plugin reads as text without a schema.
TEXT = {".pbtxt", ".prototxt", ".nntxt", ".textproto"}

#: Profiles with an identifier, before one of the same format without.
SUPERSEDES = {"mslite": ["mslite-0"], "mslite-1": ["mslite-0"]}

# bundle id -> [(profile name, schema dir, schema file[:root message], extensions, magic (offset, bytes))]
BUNDLES = {
    "armnn": [("armnn", "armnn", "schema.fbs", [".armnn"], [(4, b"ARMN")])],
    # The weights can be in a file of their own, which the bigdl_weights plugin reads.
    "bigdl": [("bigdl", "bigdl", "bigdl.proto:.com.intel.analytics.bigdl.serialization.BigDLModule", [".bigdl", ".model"], [])],
    # Extensions of protobuf's text format, too: a message has the same tree in both.
    # What the om plugin finds in a file: the model, and what the chip has to do, which was a graph in the older ones.
    "ascend": [("om-model", "ascend", "ge_ir.proto:.ge.proto.ModelDef", [], []), ("om-graph", "ascend", "ge_ir.proto:.ge.proto.GraphDef", [], []), ("om-tasks", "ascend", "ge_task.proto:.domi.ModelTaskDef", [], [])],
    "caffe": [("caffe", "caffe", "caffe.proto:.caffe.NetParameter", [".caffemodel", ".prototxt", ".pbtxt"], [])],
    "caffe2": [("caffe2", "caffe2", "caffe2.proto:.caffe2.NetDef", [".pb", ".pbtxt", ".prototxt"], [])],
    # The second is what the metadata CIRCLE_TRAINING of a model holds.
    "catboost": [("catboost-core", "catboost", "model.fbs", [], []), ("catboost-ctr", "catboost", "ctr_data.fbs", [], [])],
    "circle": [("circle", "circle", "schema.fbs", [".circle"], [(4, b"CIR0")]), ("circle-training", "circle", "traininfo.fbs", [".circletr"], [(4, b"CTR0")])],
    # Version 2; the cntk plugin finds the message of a large model.
    "cntk": [("cntk-v2", "cntk", "CNTK.proto:.CNTK.proto.Dictionary", [".model", ".cntk", ".dnn", ".cmf"], [])],
    "coreml": [("coreml", "coreml", "Model.proto:.CoreML.Specification.Model", [".mlmodel"], [])],
    # Members of an archive. Only the first files have no header before the flatbuffer: the dlc plugin reads that and says which version it is.
    "dlc": [("dlc-v3-model", "dlc", "v3_model.fbs", [".dlc"], [(4, b"NETD")]), ("dlc-v3-params", "dlc", "v3_params.fbs", [".params"], [(4, b"NETP")])],
    "dlc-v4": [("dlc-v4-model", "dlc", "v4_model.fbs", [], []), ("dlc-v4-params", "dlc", "v4_params.fbs", [], []), ("dlc-v4-params64", "dlc", "v4_params64.fbs", [], [])],
    # Older files are only this; the samsung_nnc plugin finds it in the others.
    "ennc": [("ennc", "ennc", "schema.fbs", [".nnc"], [(4, b"ENNC")])],
    "espdl": [("espdl-model", "espdl", "schema.fbs", [], [])],
    # Constants and what other programs run can be in segments after the program.
    "executorch": [("executorch", "executorch", "program.fbs", [".pte"], [(4, b"ET12")]), ("flat-tensor", "executorch", "flat_tensor.fbs", [".ptd"], [(4, b"FT01")])],
    # What the hef plugin finds in a file.
    "hailo": [("hef-proto", "hailo", "hef.proto:.hailort.ProtoHEFHef", [], [])],
    "jax-export": [("jax-export", "jax_export", "schema.fbs", [".jax", ".jax_export", ".jax_exported"], [])],
    "kann": [("kann", "kann", "schema.fbs", [".kgraph"], [(4, b"KaNN")])],
    # Parts of a file that the litertlm plugin finds.
    "litertlm": [("litertlm-header", "litertlm", "schema.fbs", [], [])],
    "litertlm-metadata": [
        ("litertlm-" + name.replace("_", "-"), "litertlm", "runtime/proto/%s_metadata.proto:.litert.lm.proto.%sMetadata" % (name, message), [], [])
        for name, message in (("llm", "Llm"), ("embedding", "Embedding"), ("executor", "Executor"), ("text2speech", "Text2Speech"),
                              ("speech2text", "Speech2Text"), ("text2image", "Text2Image"), ("any2any", "Any2Any"))
    ],
    "mediapipe": [
        ("mediapipe-graph", "mediapipe", "mediapipe/framework/calculator.proto:.mediapipe.CalculatorGraphConfig", [".binarypb", ".pbtxt"], []),
        # Members of a bundle (.task).
        ("mediapipe-geometry", "mediapipe",
         "mediapipe/tasks/cc/vision/face_geometry/proto/geometry_pipeline_metadata.proto:.mediapipe.tasks.vision.face_geometry.proto.GeometryPipelineMetadata", [], []),
        ("mediapipe-manifest", "mediapipe", "mediapipe/tasks/metadata/bundle_manifest.proto:.mediapipe.tasks.BundleManifest", [], []),
    ],
    # What the megengine plugin finds in a file.
    "megengine": [("megengine-graph", "megengine", "schema.fbs", [], []), ("megengine-pack", "megengine", "pack_model.fbs", [], [])],
    "mindir": [("mindir", "mindir", "mind_ir.proto:.mind_ir.ModelProto", [".mindir"], [])],
    # The files of the first releases have no identifier.
    "mslite": [
        ("mslite", "mslite", "msl2/model.fbs", [".ms"], [(4, b"MSL2")]), ("mslite-1", "mslite", "msl1/model.fbs", [".ms"], [(4, b"MSL1")]),
        ("mslite-0", "mslite", "msl0/model.fbs", [".ms"], []),
    ],
    "mnn": [("mnn", "mnn", "MNN.fbs", [".mnn"], [])],
    # Members of an archive (.nnp), or files beside each other: the network is text, and the parameters are mostly binary.
    "nnabla": [("nnabla", "nnabla", "nnabla.proto:.nnabla.NNablaProtoBuf", [".nntxt", ".protobuf", ".prototxt"], [])],
    "onnx": [("onnx", "onnx", "onnx-ml.proto:.onnx.ModelProto", [".onnx", ".pb"], [])],
    "paddle": [("paddle", "paddle", "framework.proto:.paddle.framework.proto.ProgramDesc", [".pdmodel", "__model__"], [])],
    # The program in a file of Paddle Lite, which the paddle_lite plugin finds.
    "paddle-lite": [("paddle-lite-program", "paddle", "framework.fbs", [], [])],
    # Most files have more around it, which the rknn plugin reads.
    "rknn": [("rknn-model", "rknn", "schema.fbs", [".rknn"], [(4, b"RKNN")]), ("rknn-rv1106", "rknn", "rv1106.fbs", [], [])],
    # No schema of Snap's: one written from three public models. CNTK's files can have the extension too.
    "snapml": [("snapml", "snapml", "dnn.proto:.dnn.Model", [".dnn"], [])],
    "sentencepiece": [("sentencepiece", "sentencepiece", "sentencepiece_model.proto:.sentencepiece.ModelProto", [".model", ".spm"], [])],
    "tensorflow": [
        ("tf-saved-model", "tensorflow", "tensorflow/core/protobuf/saved_model.proto:.tensorflow.SavedModel", [".pb", ".pbtxt"], []),
        ("tf-meta-graph", "tensorflow", "tensorflow/core/protobuf/meta_graph.proto:.tensorflow.MetaGraphDef", [".pb", ".meta", ".pbtxt"], []),
        ("tf-graph", "tensorflow", "tensorflow/core/framework/graph.proto:.tensorflow.GraphDef", [".pb", ".graphdef", ".pbtxt"], []),
        # What the entry _CHECKPOINTABLE_OBJECT_GRAPH of a checkpoint holds.
        ("tf-object-graph", "tensorflow", "tensorflow/core/protobuf/trackable_object_graph.proto:.tensorflow.TrackableObjectGraph", [], []),
        # Records of TFRecord files; nothing says what they are but the file they are in.
        ("tf-event", "tensorflow", "tensorflow/core/util/event.proto:.tensorflow.Event", [], []),
        ("tf-example", "tensorflow", "tensorflow/core/example/example.proto:.tensorflow.Example", [], []),
        ("tf-sequence-example", "tensorflow", "tensorflow/core/example/example.proto:.tensorflow.SequenceExample", [], []),
    ],
    # The plugin looks at the version in the file to choose.
    "tosa": [("tosa", "tosa", "schema.fbs", [".tosa"], [(4, b"TOSA")]), ("tosa-v0", "tosa", "schema_v0.fbs", [".tosa"], [(4, b"TOSA")])],
    "tflite": [
        ("tflite", "tflite", "schema.fbs", [".tflite"], [(4, b"TFL3")]),
        ("tflite-metadata", "tflite_metadata", "metadata_schema.fbs", [], [(4, b"M001")]),
    ],
    "uff": [("uff", "uff", "uff.proto:.uff.MetaGraph", [".uff", ".pbtxt"], [])],
    "xmodel": [("xmodel", "xmodel", "xmodel.proto:.serial_v2.Graph", [".xmodel"], [])],
}


def version(tool):
    out = subprocess.run([tool, "--version"], capture_output=True, text=True, check=True).stdout
    m = re.search(r"(\d+\.\d+(\.\d+)?)", out)
    if not m:
        raise SystemExit("cannot read the %s version from: %r" % (tool, out))
    return m.group(1)


def varint(n):
    out = b""
    while n > 127:
        out, n = out + bytes([n & 127 | 128]), n >> 7
    return out + bytes([n])


def compile_schema(folder, src, work):
    src = os.path.join(folder, src)
    if src.endswith(".fbs"):
        subprocess.run(["flatc", "-o", work, "--binary", "--schema", src], check=True, capture_output=True)
        (out,) = [f for f in os.listdir(work) if f.endswith(".bfbs")]
        root = b""
    else:
        src, _, message = src.rpartition(":")
        out = "set.pb"
        cmd = ["protoc", "-I", folder, "--include_imports", "--descriptor_set_out=" + os.path.join(work, out), src]
        subprocess.run(cmd, check=True, capture_output=True)
        root = varint(ROOT_FIELD << 3 | 2) + varint(len(message)) + message.encode()
    with open(os.path.join(work, out), "rb") as f:
        return f.read() + root


def build(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    written = {}
    for bid, profiles in BUNDLES.items():
        flat = profiles[0][2].endswith(".fbs")
        plugin, tool, ext, fmt = ("flatbuffers", "flatc", ".bfbs", "bfbs") if flat else ("protobuf", "protoc", ".pb", "FileDescriptorSet")
        files, plist = [], []
        for name, sdir, sfile, exts, magic in profiles:
            with tempfile.TemporaryDirectory() as work:
                data = compile_schema(os.path.join(HERE, "schemas", sdir), sfile, work)
            fname = name + ext
            written[fname] = data
            files.append(msg.BundleFile(fname, fmt, hashlib.sha256(data).digest()))
            ident = msg.Identification(
                extensions=exts, magic=magic, rank="structure", supersedes=["protobuf"] if set(exts) & TEXT else SUPERSEDES.get(name, []), load_policy=msg.Full(), claims=[], container=None
            )
            plist.append(msg.BundleProfile(name, fname, ident))
        bundle = msg.SchemaBundle(bid, "%s.%s-%s" % (REVISION, tool, version(tool)), plugin, PLUGIN_VERSION, plist, files)
        written[bid + ".pparse-bundle"] = msg.encode_bundle(bundle)
    for fname, data in written.items():
        with open(os.path.join(out_dir, fname), "wb") as f:
            f.write(data)
    return written


def main():
    if "--check" in sys.argv:
        with tempfile.TemporaryDirectory() as t:
            fresh = build(t)
        bad = []
        for fname, data in fresh.items():
            try:
                with open(os.path.join(OUT, fname), "rb") as f:
                    same = f.read() == data
            except OSError:
                same = False
            if not same:
                bad.append(fname)
        if bad:
            raise SystemExit("bundles differ from the committed ones: %s" % ", ".join(bad))
        print("bundles are up to date")
        return
    for fname in build(OUT):
        print("wrote", os.path.normpath(os.path.join(OUT, fname)))


if __name__ == "__main__":
    main()
