"""``Node.load`` behaves like the driver it replaced, except where that one was wrong (TASK-82).

Every case is parsed twice, once with the frozen recursive driver (``reference_load.py``)
and once with the live ``Node.load``, and the two records from ``load_harness.run_case``
must be equal: same state steps in the same order, same outcome, same tree and parse
positions, same ``RecursionControl`` effects. That covers complete inputs, truncated
inputs, depth limits and callbacks, and loading leftover nodes through ``.value``.

The one intended difference is resuming after ``EndOfDataException``. The recursive
driver forgot what a node's last step had returned when a queued child ran out of data:
a pending ``NEXT`` was lost (the state that should have been popped ran again) and after
a pending ``ASCEND`` the node's top state ran once more. The live driver keeps the
result, so a resumed parse must equal an uninterrupted one. See
``test_truncated_then_completed_input`` for how the two are compared there.

Some inputs fail to parse or to resume for reasons of their own (the XML format parser,
TASK-84). Where the live driver does not fix the outcome, the drivers must fail the same way.
"""

from __future__ import annotations

import bz2
import collections
import gzip
import json
import pickle
import re
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple

import pytest
from fixtures_nnc import ennc, nnc3
from fixtures_7z import sevenzip_bytes
from fixtures_cuda_fatbin import sample as cuda_fatbin_sample
from fixtures_elf import sample as elf_sample
from fixtures_macho import thin as macho_image
from fixtures_pe import image as pe_image
from fixtures_java_serialization import HANDLES as JAVA_HANDLES
from fixtures_ocdbt import ANCHOR as OCDBT_ANCHOR
from fixtures_bson import Bin, doc as bson_doc
from fixtures_gguf import ARRAY as GGUF_ARRAY, STRING as GGUF_STRING, U32 as GGUF_U32, gguf_bytes, tensor as gguf_tensor
from fixtures_dl4j import dl4j_zip
from fixtures_darknet import conv as dk_conv, net, section as dk_section
from fixtures_paddle import three_records as paddle_three_records
from fixtures_flexbuffers import Indirect as FlexIndirect, Typed as FlexTyped, encode as flex
from fixtures_msgpack import Ext, Pairs, pack
from fixtures_numpy import npy_bytes, npz_bytes
from fixtures_mlnet import archive as mlnet_archive, linear_bytes as mlnet_linear
from fixtures_nnabla import archive as nnabla_archive, nnb_bytes
from fixtures_protobuf_text import GRAPH
from fixtures_sentencepiece import charsmap as sentencepiece_charsmap, model as sentencepiece_model
from fixtures_rar import file4, file5, rar4, rar5
from fixtures_tar import tar_bytes
from fixtures_tf_table import V2_SLICED
from fixtures_tfrecord import TFRECORD_OPAQUE
from fixtures_mlir import mlir_fixture
from fixtures_tensorrt import modern_plan, wrapped
from fixtures_tflite import tiny_tflite
from fixtures_hdf5 import sample as hdf5_sample
from fixtures_keras import sample as keras_sample
from fixtures_ubjson import Typed, ubj
from fixtures_xir_hailo_nnef import GRAPH as NNEF_GRAPH
from fixtures_xir_hailo_nnef import HN, QUANT, dat, har, hef, xmodel
from fixtures_xz import xz_bytes
from thirdparty.pparse.lazy.protobuf import XMODEL_OPTIONS
from fixtures_zarr import ZARR_V2
from fixtures_batch import BATCH
from test_onednn_parser import dump as onednn_dump
from load_harness import DRIVERS, Trace, explain, nodes_of, run_case, snapshot, snapshot_digest
from pparse_fixtures import (
    DATA_DIR,
    FLATBUFFERS_SCHEMA,
    XML_DOC,
    file_extraction,
    flatbuffers_bytes,
    om_bytes,
    pytorch_zip_bytes,
    quiet,
    safetensors_bytes,
    zip_bytes,
)
from reference_load import reference_driver
from toy_script_parser import MODULE as script_module
from toy_script_parser import ScriptState
from toy_script_parser import configure_pparser as script_parser

import thirdparty.pparse.lib as pparse

LAZY = "thirdparty.pparse.lazy."
_DK_ORACLE = Path(__file__).resolve().parent.parent / "labs" / "darknet" / "oracle"


class Case(NamedTuple):
    module: Any  # registry name, or a configure_pparser function
    key: str
    name: str
    doc: bytes
    options: Dict[str, Any] = {}


def _varint(n: int) -> bytes:
    out = b""
    while True:
        byte, n = n & 0x7F, n >> 7
        out += bytes([byte | (0x80 if n else 0)])
        if not n:
            return out


def _field(number: int, payload: Any) -> bytes:
    """Encode one protobuf field: an int as a varint, bytes as length-delimited."""
    if isinstance(payload, int):
        return _varint(number << 3) + _varint(payload)
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def _onnx_bytes() -> bytes:
    """A tiny ONNX ModelProto: one node and two initializers (one above ``defer_bytes``)."""
    node = _field(1, b"x") + _field(2, b"y") + _field(3, b"relu0") + _field(4, b"Relu")
    small = _field(1, 2) + _field(2, 1) + _field(8, b"w") + _field(9, bytes(8))
    large = _field(1, 64) + _field(2, 1) + _field(8, b"big") + _field(9, bytes(range(256)))
    graph = _field(1, node) + _field(2, b"g") + _field(5, small) + _field(5, large)
    return _field(1, 7) + _field(2, b"pparse-test") + _field(7, graph)


def _json_nested(depth: int) -> bytes:
    doc: Any = {"leaf": [1, "two", None]}
    for i in range(depth):
        doc = {"k": [i, doc, {"s": "x" * (i % 5)}], "after": i}
    return json.dumps(doc).encode()


XML_NESTED = (
    b'<?xml version="1.0"?>\n<!-- c --><a x="1" y="two"><b><c>t1</c><d/></b><?pi z?>tail<e k="v">text</e></a>\n'
)

TFLITE_OPTIONS = {
    "ext_list": [".tflite"],
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "fbs/tflite/schema.json",
}
TOSA_OPTIONS = {
    "ext_list": [".tosa"],
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "fbs/tosa/schema.json",
}
LABS_TOSA = Path(__file__).resolve().parent.parent / "labs" / "tosa"
SENTENCEPIECE_OPTIONS = {
    "ext_list": [".model"],
    "init_msgtype": ".sentencepiece.ModelProto",
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "proto/sentencepiece_model.pb",
}
ONNX_OPTIONS = {
    "ext_list": [".onnx"],
    "init_msgtype": ".onnx.ModelProto",
    "pkg_namespace": "thirdparty.pparse.data",
    "relative_path": "proto/onnx.pb",
    "defer_bytes": 64,
}


def _script(text: str) -> Case:
    """A case for the toy parser in ``toy_script_parser.py`` (its docstring explains the script)."""
    return Case(script_parser, "script", "d.script", text.encode())


# Situations no real parser produces; see toy_script_parser.py for the notation.
SCRIPTS: Dict[str, Case] = {
    "script-several-queued": _script("ab(c)(d)(e);f."),
    "script-nested-queues": _script("a(b(c)(d(e);f)g)(h);i(j(k));l."),
    "script-ascend-with-queue": _script("a(b(c;d)e)^(f)."),
    "script-child-ascends-with-queue": _script("a(b(c)^d(e))f."),
    "script-end-of-node-with-queue": _script("a(b;c)!d."),
    "script-child-end-of-node": _script("a(b(c)!d)(e);f."),
    "script-stacked-states": _script("a+b(c+d+;e);f+."),
    "script-bad-result": _script("a(b?c)d."),
    "script-child-unsupported": _script("a(b(c)#d)(e);f."),
    "script-unqueued-children": _script("a[b(c)]d(e[f]);g[h]."),
    "script-steps-without-children": _script("a;b;c;(d;e;);f."),
    # A child that can stop for more data while its parent's last step returned NEXT. The
    # recursive driver forgot that NEXT when the child raised, so after a resume the
    # stacked state ran a second time (and queued a second child).
    "script-open-child": _script("a<b(c)d>e;f."),
    "script-open-nested": _script("a<b<c>d>e<f>;g."),
    # The same with ASCEND: the node is finished apart from a child that can stop for data.
    "script-ascend-open-child": _script("a~b(c)d<e>f>"),
}

CASES: Dict[str, Case] = {
    **SCRIPTS,
    **{name: Case("thirdparty.pparse.lazy." + m, k, f, d, o) for name, (m, k, f, d, o) in BATCH.items()},
    "protobuf-text": Case(LAZY + "protobuf_text", "protobuf_text", "graph.pbtxt", GRAPH),
    "tfrecord": Case(LAZY + "tfrecord", "tfrecord", "data.tfrecord", TFRECORD_OPAQUE),
    "mlir": Case(LAZY + "mlir", "mlir", "m.mlirbc", mlir_fixture("resource.v6.mlirbc")),
    "jax-export": Case(LAZY + "jax_export", "jax_export", "f.jax", (DATA_DIR / "jax_export" / "float32.jax").read_bytes()),
    "nnc-bare": Case(LAZY + "nnc", "nnc", "m.nnc", ennc(27)),
    "nnc3": Case(LAZY + "nnc", "nnc", "m.nnc", nnc3(29)),
    "nnr": Case(LAZY + "nnr", "nnr", "m.nnc", (DATA_DIR / "nnr" / "small.nnc").read_bytes()),
    "litertlm": Case(LAZY + "litertlm", "litertlm", "m.litertlm", (DATA_DIR / "litertlm" / "test_hf_tokenizer.litertlm").read_bytes()),
    "mxnet": Case(LAZY + "mxnet", "mxnet", "m.params", (DATA_DIR / "mxnet" / "tiny-0000.params").read_bytes()),
    "tvm": Case(LAZY + "tvm", "tvm", "m.params", (DATA_DIR / "tvm" / "modern.params").read_bytes()),
    "rknn": Case(LAZY + "rknn", "rknn", "tiny.rknn", (DATA_DIR / "rknn" / "tiny.rknn").read_bytes()),
    "mlir-nested": Case(LAZY + "mlir", "mlir", "m.mlirbc", mlir_fixture("dense.v4.mlirbc")),
    "tf-table": Case(LAZY + "tf_table", "tf_table", "data.sst", V2_SLICED),
    "ocdbt": Case(LAZY + "tensorstore_ocdbt", "tensorstore_ocdbt", "manifest.ocdbt", OCDBT_ANCHOR),
    "zarr": Case(LAZY + "zarr", "zarr", ".zarray", ZARR_V2),
    "java-serialization": Case(LAZY + "java_serialization", "java_serialization", "data.ser", JAVA_HANDLES),
    "cuda-fatbin": Case(LAZY + "cuda_fatbin", "cuda-fatbin", "cuda.fatbin", cuda_fatbin_sample()),
    "pe": Case(LAZY + "pe", "pe", "mod.dll", pe_image()),
    "macho": Case(LAZY + "macho", "macho", "mod.dylib", macho_image()),
    "elf": Case(LAZY + "elf", "elf", "d.elf", elf_sample()[0]),
    "json": Case(
        LAZY + "json", "json", "d.json", b'{"a": [1, 22, {"b": "text", "n": null}], "c": {"d": [true, 3.25e2]}}'
    ),
    "json-nested": Case(LAZY + "json", "json", "d.json", _json_nested(12)),
    "json-scalar": Case(LAZY + "json", "json", "d.json", b"12345"),
    "flexbuffers": Case(
        LAZY + "flexbuffers",
        "flexbuffers",
        "d.flexbuffers",
        flex({"a": [1, 22, {"b": "text", "n": None}], "c": [[True], FlexIndirect("int", 5), FlexTyped("float", [1.5])], "d": {}}),
    ),
    "flexbuffers-deferred": Case(
        LAZY + "flexbuffers",
        "flexbuffers",
        "d.flexbuffers",
        flex({"long string": [b"0123456789", FlexTyped("int", list(range(8)))], "k": [1]}),
        {"defer_bytes": 4},
    ),
    "msgpack": Case(
        LAZY + "msgpack",
        "msgpack",
        "d.msgpack",
        pack({"a": [1, 22, {"b": "text", "n": None}], "c": Pairs([([True], 325.0), ({}, b"x")])}) + pack([[2]]),
    ),
    # Ext nodes are not required: the parent steps over them, so a limit may skip them.
    "msgpack-ext": Case(LAZY + "msgpack", "msgpack", "d.msgpack", pack([Ext(1, b"abc"), [Ext(2, b"")], 5])),
    "msgpack-deferred": Case(
        LAZY + "msgpack",
        "msgpack",
        "d.msgpack",
        pack({"long string": [b"0123456789", Ext(1, b"abcdefgh")], "k": 1}),
        {"defer_bytes": 4},
    ),
    "bson": Case(LAZY + "bson", "bson", "d.bson", bson_doc({"a": [1, {"b": "text", "n": None}], "c": 2.5}) + bson_doc({})),
    # Binary and tagged nodes are not required: a limit may skip them.
    "bson-nodes": Case(
        LAZY + "bson", "bson", "d.bson", bson_doc({"u": Bin(4, b"abc"), "l": "long string", "k": 1}), {"defer_bytes": 4}
    ),
    "ubjson": Case(LAZY + "ubjson", "ubjson", "d.ubj", ubj({"a": [1, {"b": "text", "n": None}], "c": 2.5}) + ubj([[2]])),
    # Packed array nodes are not required: a limit may skip them.
    "ubjson-nodes": Case(
        LAZY + "ubjson", "ubjson", "d.ubj", ubj({"t": Typed("l", [1, 2, 3]), "l": "long string", "k": 1}), {"defer_bytes": 4}
    ),
    # HDF5 objects are found by address: no child is required, a limit may skip any of them.
    "hdf5": Case(LAZY + "hdf5", "hdf5", "d.h5", hdf5_sample("compact.h5")),
    "hdf5-tree": Case(LAZY + "hdf5", "hdf5", "d.h5", hdf5_sample("earliest.h5"), {"defer_bytes": 64}),
    "hdf5-new": Case(LAZY + "hdf5", "hdf5", "d.h5", hdf5_sample("new-latest.h5"), {"defer_bytes": 64}),
    "hdf5-dense": Case(LAZY + "hdf5", "hdf5", "d.h5", hdf5_sample("dense-latest.h5"), {"defer_bytes": 64}),
    "keras-native": Case(LAZY + "keras", "keras", "d.keras", keras_sample("seq.keras")),
    "hdf5-keras": Case(LAZY + "keras", "keras", "d.h5", keras_sample("seq-legacy.h5")),
    "keras-index": Case(LAZY + "keras", "keras", "d.weights.json", keras_sample("shard.weights.json")),
    "xml": Case(LAZY + "xml", "xml", "d.xml", XML_DOC),
    "xml-nested": Case(LAZY + "xml", "xml", "d.xml", XML_NESTED),
    "pickle": Case(
        LAZY + "pickle",
        "pkl",
        "d.pkl",
        pickle.dumps({"a": [1, 2, (3, 4, 5, 6)], "b": collections.OrderedDict(k="v" * 40), "c": 2**70}, 2),
    ),
    "zip-stored": Case(
        LAZY + "zip", "zip", "d.zip", zip_bytes({"a": b"hello" * 60, "b": b"x"}, data_descriptors=False)
    ),
    "zip-deflate": Case(
        LAZY + "zip",
        "zip",
        "d.zip",
        zip_bytes({"a": b"hello" * 60, "b": b"xyz" * 30}, zipfile.ZIP_DEFLATED, data_descriptors=False),
    ),
    "pytorch": Case(LAZY + "pytorch", "pt", "m.pt", pytorch_zip_bytes()),
    "nnabla-nnp": Case(LAZY + "nnabla", "nnabla", "model.nnp", nnabla_archive()),
    "nnabla-nnb": Case(LAZY + "nnabla", "nnabla", "model.nnb", nnb_bytes()),
    "mlnet-archive": Case(LAZY + "mlnet", "mlnet", "model.mlnet", mlnet_archive()),
    "mlnet-model": Case(LAZY + "mlnet", "mlnet", "Model.key", mlnet_linear()),
    "numpy-npy": Case(LAZY + "numpy", "numpy", "weights.npy", npy_bytes()),
    "numpy-npz": Case(LAZY + "numpy", "numpy", "empty.npz", npz_bytes(weight=[1, 2])),
    "safetensors": Case(
        LAZY + "safetensors",
        "safetensors",
        "m.safetensors",
        safetensors_bytes({"x": (3, 4), "y": (5,)}, metadata={"format": "pt"}),
    ),
    "om": Case(LAZY + "om", "om", "m.om", om_bytes()),
    "tensorrt": Case(LAZY + "tensorrt", "tensorrt", "m.engine", wrapped(modern_plan())),
    "dl4j": Case(LAZY + "dl4j", "dl4j", "m.zip", dl4j_zip()),
    "darknet-cfg": Case(
        LAZY + "darknet.cfg",
        "darknet_cfg",
        "m.cfg",
        (net(8, 8, 3) + dk_conv(4, 3) + dk_section("maxpool", size=2, stride=2) + dk_conv(2, 1, bn=False)).encode(),
    ),
    **(
        {
            "darknet": Case(
                LAZY + "darknet", "darknet", "m.weights", (_DK_ORACLE / "conv.weights").read_bytes(),
                {"cfg": str(_DK_ORACLE / "conv.cfg")},
            )
        }
        if (_DK_ORACLE / "conv.weights").exists()
        else {}
    ),
    "gguf": Case(
        LAZY + "gguf",
        "gguf",
        "m.gguf",
        gguf_bytes(
            [("general.architecture", GGUF_STRING, "llama"), ("n", GGUF_U32, 5),
             ("s", GGUF_ARRAY, (GGUF_STRING, ["p", "q"])),
             ("nest", GGUF_ARRAY, (GGUF_ARRAY, [(GGUF_STRING, ["x"]), (GGUF_U32, [1, 2])]))],
            [gguf_tensor("a", [3, 2]), gguf_tensor("b", [5], 1)],
        ),
    ),
    "flatbuffers": Case(
        LAZY + "flatbuffers", "flatbuffers", "x.bin", flatbuffers_bytes(), {"json_schema": FLATBUFFERS_SCHEMA}
    ),
    "tflite": Case(LAZY + "flatbuffers", "flatbuffers", "m.tflite", tiny_tflite(), TFLITE_OPTIONS),
    "tosa": Case(LAZY + "flatbuffers", "flatbuffers", "m.tosa", (LABS_TOSA / "conv2d_256x256x3_f32.tosa").read_bytes(), TOSA_OPTIONS),
    "onnx": Case(LAZY + "protobuf", "onnx", "m.onnx", _onnx_bytes(), ONNX_OPTIONS),
    "xmodel": Case(LAZY + "protobuf", "protobuf", "m.xmodel", xmodel(), XMODEL_OPTIONS),
    "hailo-hef": Case(LAZY + "hailo", "hailo", "m.hef", hef()),
    "hailo-har": Case(LAZY + "hailo", "hailo", "m.har", har()),
    "hailo-hn": Case(LAZY + "hailo", "hailo", "m.hn", HN),
    "onednn": Case(LAZY + "onednn", "onednn", "m.json", onednn_dump()),
    "nnef-graph": Case(LAZY + "nnef", "nnef", "graph.nnef", NNEF_GRAPH),
    "nnef-quant": Case(LAZY + "nnef", "nnef", "graph.quant", QUANT),
    "nnef-tensor": Case(LAZY + "nnef", "nnef", "m.dat", dat()),
    "sentencepiece": Case(
        LAZY + "protobuf", "sentencepiece", "m.model", sentencepiece_model(cmap=sentencepiece_charsmap(256)),
        {**SENTENCEPIECE_OPTIONS, "defer_bytes": 64},
    ),
    "paddle-tensors": Case(LAZY + "paddle.tensors", "paddle_tensors", "m.pdiparams", paddle_three_records()),
    "gzip": Case(
        LAZY + "gzip", "gzip", "d.gz", gzip.compress(b"one " * 200, mtime=0) + gzip.compress(b"two " * 50, mtime=0)
    ),
    "bzip2": Case(LAZY + "bzip2", "bzip2", "d.bz2", bz2.compress(b"one " * 200) + bz2.compress(b"two " * 50)),
    "xz": Case(LAZY + "xz", "xz", "d.xz", xz_bytes([b"one " * 100, b"two " * 50], 1) + xz_bytes([b"three " * 20], 1)),
    "tar": Case(
        LAZY + "tar",
        "tar",
        "d.tar",
        tar_bytes(
            [{"path": "a.txt", "data": b"x" * 700}, {"path": "dir/b", "data": b"y" * 10}, {"path": "c", "data": b""}],
            "ustar",
        ),
    ),
    "rar5": Case(
        LAZY + "rar",
        "rar",
        "d.rar",
        rar5([file5("a.txt", b"x" * 700), file5("d", is_dir=True, crc=None), file5("d/b", b"y" * 10), file5("c")]),
    ),
    "rar4": Case(
        LAZY + "rar", "rar", "d.rar", rar4([file4("a.txt", b"x" * 700), file4("d/b", b"y" * 10), file4("c")])
    ),
    "7z": Case(
        LAZY + "sevenzip", "7z", "d.7z", sevenzip_bytes({"a.txt": b"hello " * 40, "d/b.bin": bytes(range(200))})
    ),
}


def _cuts(doc: bytes, count: int = 9) -> List[int]:
    """A spread of cut points, always including the first and last byte."""
    n = len(doc)
    if n <= 2:
        return list(range(1, n))
    points = {1, 2, n - 1, n - 2} | {max(1, (n * i) // (count + 1)) for i in range(1, count + 1)}
    return sorted(p for p in points if 0 < p < n)


RECURSION_SPECS: Dict[str, Dict[str, Any]] = {
    "max0": {"max_depth": 0},
    "max1": {"max_depth": 1},
    "max2": {"max_depth": 2},
    "max3": {"max_depth": 3},
    "max5-recorded": {"max_depth": 5, "record": True},
    "min2-max1": {"min_depth": 2, "max_depth": 1},
    "min1-stop-every-2": {"min_depth": 1, "stop_every": 2},
    "stop-every-3": {"stop_every": 3},
    "stop-every-1": {"stop_every": 1},
    "raise-after-3": {"raise_after": 3},
    "raise-after-0": {"raise_after": 0},
    "recorded": {"record": True},
}


# Cases whose parser marks children as required (TASK-85). The live driver loads those
# whatever the control says; the frozen recursive driver knows nothing of the mark and
# skips them (and then fails, hangs or returns a wrong tree). So under a control that
# skips nodes the two drivers differ on purpose for these cases, and the live driver is
# checked on its own (here and in test_load_limits.py).
HAS_REQUIRED_CHILDREN = {
    "imgdnn",
    "imgdnn-params",
    "tf-graph",
    "tf-text",
    "tf-meta",
    "tf-saved",
    "tf-memmapped",
    "xgboost-json",
    "xgboost-ubj",
    "mediapipe-graph",
    "mediapipe-text",
    "uff",
    "cntk-v2",
    "sklearn",
    "megengine",
    "dlc-archive",
    "dlc-member",
    "espdl-model",
    "espdl-package",
    "openvino",
    "lasagne-p2",
    "lasagne-p4",
    "lasagne-joblib",
    "transformers-config",
    "transformers-bin-index",
    "flax-state",
    "flax-chunked",
    "flax-metadata",
    "coreml-network",
    "coreml-program",
    "coreml-manifest",
    "qnn-net",
    "espresso-net",
    "catboost",
    "hailo-har",
    "hailo-hn",
    "onednn",
    "mlnet-archive",
    "mlnet-model",
    "nnabla-nnp",
    "nnc-bare",
    "nnc3",
    "numpy-npz",
    "dl4j",
    "gguf",
    "darknet-cfg",
    "darknet",
    "paddle-tensors",
    "protobuf-text",
    "tfrecord",
    "mlir",
    "jax-export",
    "litertlm",
    "mxnet",
    "tvm",
    "rknn",
    "mlir-nested",
    "tf-table",
    "ocdbt",
    "zarr",
    "java-serialization",
    "elf",
    "macho",
    "pe",
    "cuda-fatbin",
    "keras-native",
    "hdf5-keras",
    "keras-index",
    "json",
    "json-nested",
    "msgpack",
    "msgpack-ext",
    "msgpack-deferred",
    "bson",
    "bson-nodes",
    "ubjson",
    "ubjson-nodes",
    "xml",
    "xml-nested",
    "pickle",
    "zip-stored",
    "zip-deflate",
    "pytorch",
    "pytorch-views_legacy",
    "pytorch-script",
    "pytorch-export",
    "safetensors",
    "tar",
    "rar5",
    "rar4",
    "gzip",
}
# Controls that skip nothing: the drivers must agree under these for every case.
SKIPS_NOTHING = {"recorded", "raise-after-3", "raise-after-0"}


def _both(case: Case, **how: Any) -> Dict[str, Any]:
    """Run ``case`` through both drivers, require equal records, and return the record."""
    records = {}
    for driver in DRIVERS:
        with quiet():
            records[driver] = run_case(case.doc, case.module, case.key, case.name, case.options, driver=driver, **how)
    difference = explain(records["reference"], records["current"])
    assert not difference, difference
    assert records["current"]["bad_parents"] == [], "a queued child does not name the queuing node as its parent"
    return records["current"]


# ----- the two drivers agree -----


@pytest.mark.parametrize("name", sorted(CASES))
def test_complete_input(name: str) -> None:
    record = _both(CASES[name], touching=True)
    assert record["first_trace"]["count"] > 0


@pytest.mark.parametrize("name", sorted(CASES))
def test_truncated_input(name: str) -> None:
    case = CASES[name]
    for cut in _cuts(case.doc):
        _both(case, cut=cut)


@pytest.mark.parametrize("name", sorted(CASES))
def test_truncated_then_completed_input(name: str) -> None:
    """Stop for more data at a cut point, complete the data, load again.

    Up to the stop the drivers must agree. After it:

    - if the live driver's tree equals an uninterrupted parse, that is the right answer,
      whatever the recursive driver did;
    - it must never be wrong where the recursive driver was right;
    - where both are wrong (the input cannot be resumed at that point for reasons outside
      the driver) the two records must be equal.
    """
    case = CASES[name]
    full = _full_tree(case)
    for cut in _cuts(case.doc):
        records = {}
        for driver in DRIVERS:
            with quiet():
                records[driver] = run_case(
                    case.doc,
                    case.module,
                    case.key,
                    case.name,
                    case.options,
                    driver=driver,
                    cut=cut,
                    grow=True,
                    touching=True,
                )
        old, new = records["reference"], records["current"]
        before = ("first", "first_trace", "first_tree")
        difference = explain({k: old[k] for k in before}, {k: new[k] for k in before})
        assert not difference, f"cut {cut}: {difference}"
        assert new["bad_parents"] == []
        old_right = old["resumed"] == "ok" and old["resumed_tree"] == full
        new_right = new["resumed"] == "ok" and new["resumed_tree"] == full
        if new_right:
            continue
        assert not old_right, f"cut {cut}: the recursive driver resumed to the full tree, the live one did not"
        difference = explain(old, new)
        assert not difference, f"cut {cut}: {difference}"


def _full_tree(case: Case, driver: str = "current") -> Any:
    with quiet():
        return run_case(case.doc, case.module, case.key, case.name, case.options, driver=driver)["first_tree"]


def _resumes_right(case: Case, cut: int, full: Any) -> bool:
    with quiet():
        record = run_case(
            case.doc, case.module, case.key, case.name, case.options, driver="current", cut=cut, grow=True
        )
    return record["resumed"] == "ok" and record["resumed_tree"] == full


@pytest.mark.parametrize(
    "name",
    [
        "script-open-child",
        "script-open-nested",
        "script-ascend-open-child",
        "script-nested-queues",
        "script-stacked-states",
    ]
    + ["xmodel", "hailo-hef", "onednn", "nnef-graph", "nnef-quant", "nnef-tensor", "flatbuffers", "gzip", "mlnet-model", "nnabla-nnb", "numpy-npy", "numpy-npz", "om", "onnx", "pickle", "safetensors", "sentencepiece", "tflite", "tosa", "xml", "xml-nested", "nnc-bare", "nnr", "cambricon-text", "cambricon-binary"],
)
def test_resume_at_every_byte_equals_an_uninterrupted_parse(name: str) -> None:
    """A pending ``NEXT`` or ``ASCEND`` survives a stop: tree, states and positions are the full parse's."""
    case = CASES[name]
    full = _full_tree(case)
    wrong = [cut for cut in range(1, len(case.doc)) if not _resumes_right(case, cut, full)]
    assert wrong == []


def test_the_recursive_driver_lost_a_pending_next() -> None:
    """What the fix is about, shown on the frozen driver: ``a<b(c)d>e;f.`` cut inside the ``<`` child."""
    case = SCRIPTS["script-open-child"]
    full = _full_tree(case, "reference")
    with quiet():
        old = run_case(case.doc, case.module, case.key, case.name, driver="reference", cut=4, grow=True)
        new = run_case(case.doc, case.module, case.key, case.name, driver="current", cut=4, grow=True)
    assert old["resumed"] == "ok" and old["resumed_tree"] != full
    assert new["resumed"] == "ok" and new["resumed_tree"] == full
    # After the resume the stacked state ran again with the recursive driver, not with the live one.
    assert [e[1] for e in _steps(old, "resumed_trace")].count("ScriptOpen") == 1
    assert [e[1] for e in _steps(new, "resumed_trace")].count("ScriptOpen") == 0


@pytest.mark.parametrize("spec", sorted(RECURSION_SPECS))
@pytest.mark.parametrize("name", sorted(CASES))
def test_recursion_control(name: str, spec: str) -> None:
    case = CASES[name]
    if name in HAS_REQUIRED_CHILDREN and spec not in SKIPS_NOTHING:
        with quiet():
            record = run_case(
                case.doc,
                case.module,
                case.key,
                case.name,
                case.options,
                driver="current",
                recursion=RECURSION_SPECS[spec],
                touching=True,
            )
        assert record["first"] == "ok", "a control that only skips cannot break a parser that marks what it needs"
        assert record["bad_parents"] == []
    else:
        record = _both(case, recursion=RECURSION_SPECS[spec], touching=True)
    depth_after, _deepest, _seen = record["recursion"]
    assert depth_after == 0, "the depth counter must be back at its starting value, also after an error"


@pytest.mark.parametrize("name", ["json-nested", "pickle", "zip-deflate", "tar"])
def test_truncated_with_recursion_control(name: str) -> None:
    """All four parsers mark required children, so only the control that skips nothing is compared.

    Under the skipping controls the live driver must stop for data exactly where an
    unlimited load stops, and then resume to the same tree as that one.
    """
    case = CASES[name]
    for cut in _cuts(case.doc, 5):
        _both(case, cut=cut, grow=True, recursion=RECURSION_SPECS["raise-after-3"], touching=True)
        with quiet():
            plain = run_case(
                case.doc, case.module, case.key, case.name, case.options, driver="current", cut=cut, grow=True
            )
        for spec in ("max1", "stop-every-3"):
            with quiet():
                record = run_case(
                    case.doc,
                    case.module,
                    case.key,
                    case.name,
                    case.options,
                    driver="current",
                    cut=cut,
                    grow=True,
                    recursion=RECURSION_SPECS[spec],
                )
            assert record["first"] == plain["first"], f"cut {cut}, {spec}"
            assert record["first_tree"] == plain["first_tree"], f"cut {cut}, {spec}"
            assert record["recursion"][0] == 0
            assert record["resumed"] == plain["resumed"] == "ok", f"cut {cut}, {spec}"
            assert record["resumed_tree"] == plain["resumed_tree"], f"cut {cut}, {spec}"


def test_json_resumes_at_every_byte() -> None:
    case = CASES["json"]
    for cut in range(1, len(case.doc)):
        record = _both(case, cut=cut, grow=True)
        assert record["resumed"] == "ok", f"cut {cut}: {record['resumed']}"


# ----- file-backed and view-based inputs -----


def _view_record(view_cls: Any, path: str, driver: str) -> Dict[str, Any]:
    def body() -> Dict[str, Any]:
        with Trace(keep=2_000, budget=None) as trace:
            view = view_cls().open_fpath(path)
        tree = snapshot_digest(view.root_node())
        return {
            "errors": [f"{type(e).__name__}: {e}" for e in view.errors],
            "trace": trace.summary(),
            "bad_parents": list(trace.bad_parents),
            "tree": tree,
        }

    with quiet():
        if driver == "reference":
            with reference_driver():
                return body()
        return body()


def test_safetensors_index_over_files(safetensors_index_dir: Path) -> None:
    index = sorted(safetensors_index_dir.glob("*.json"))[0]
    records = {}
    for driver in DRIVERS:

        def body() -> Dict[str, Any]:
            with Trace() as trace:
                extraction = file_extraction(index)
                factory = pparse.default_registry().parser(LAZY + "safetensors.index")
                root = factory()(extraction, "safetensors_index").new_result_root()
                root.load()
                for node in nodes_of(root):
                    node.value  # tensor data nodes load on demand
            return {"trace": trace.summary(), "bad_parents": list(trace.bad_parents), "tree": snapshot(root)}

        with quiet():
            if driver == "reference":
                with reference_driver():
                    records[driver] = body()
            else:
                records[driver] = body()
    assert not explain(records["reference"], records["current"])
    assert records["current"]["bad_parents"] == []


@pytest.mark.parametrize(
    "name,view",
    [
        ("yolov5su.onnx", "onnx.Onnx"),
        ("yolov5su_float32.tflite", "tflite.TFLite"),
        ("yolov5su.safetensors", "safetensors.SafeTensors"),
        ("yolov5su.pt", "pytorch.PyTorch"),
    ],
)
def test_models(name: str, view: str, yolo: Callable[[str], Path]) -> None:
    import importlib

    module_name, cls_name = view.split(".")
    view_cls = getattr(importlib.import_module(f"thirdparty.pparse.view.{module_name}"), cls_name)
    path = str(yolo(name))
    records = {driver: _view_record(view_cls, path, driver) for driver in DRIVERS}
    difference = explain(records["reference"], records["current"])
    assert not difference, difference
    assert records["current"]["bad_parents"] == []
    assert records["current"]["trace"]["count"] > 0


# ----- properties of the order itself (true for both drivers) -----


def _steps(record: Dict[str, Any], field: str = "first_trace") -> List[Any]:
    return [e for e in record[field]["events"] if e[0] == "step"]


def _visits(record: Dict[str, Any], field: str = "first_trace") -> List[int]:
    """Offsets of the nodes whose states ran, in order."""
    return [e[2] for e in _steps(record, field)]


def test_a_step_finishes_before_any_child_it_queued_runs() -> None:
    """One step reads the local fields ``a`` and ``b`` and queues three children; then they run in file order."""
    record = _both(SCRIPTS["script-several-queued"])
    events = record["first_trace"]["events"]
    assert events[0] == ("step", "ScriptRun", 0, 0)
    assert events[1] == ("result", "AGAIN", 3), "the first step ends with three children queued and none started"
    assert _visits(record) == [0, 3, 6, 9, 0], "children in queue order, then the parent's next step"


def test_a_child_and_everything_under_it_finish_before_its_next_sibling_starts() -> None:
    record = _both(SCRIPTS["script-nested-queues"])
    # a(b(c)(d(e);f)g)(h);i(j(k));l.   offsets: b-node 2, c 4, d-node 7, e 9, h 17, j-node 22, k 24
    assert _visits(record) == [0, 2, 4, 7, 9, 7, 17, 0, 22, 24, 0]


def test_children_queued_by_the_last_step_are_still_loaded() -> None:
    """A node that returns ``ASCEND`` with children queued is done only after they have run."""
    record = _both(SCRIPTS["script-ascend-with-queue"])
    assert record["first"] == "ok"
    assert _visits(record) == [0, 2, 4, 4]


def test_end_of_node_leaves_queued_children_unloaded() -> None:
    """``EndOfNodeException`` ends the node at once; what it queued stays queued and unloaded."""
    record = _both(SCRIPTS["script-end-of-node-with-queue"])
    assert record["first"] == "ok"
    assert _visits(record) == [0]
    root = next(e for e in record["first_tree"] if e[1] == "node")
    done, _states, _position, queued, _snap = root[6]
    assert done and queued == (2,)


def test_children_are_visited_depth_first_in_queue_order() -> None:
    """In ``{"a": {"b": {"c": 1}, "d": 2}, "e": 3}`` the object under ``b`` is finished before ``d`` is read."""
    doc = b'{"a": {"b": {"c": 1}, "d": 2}, "e": 3}'
    record = _both(Case(LAZY + "json", "json", "d.json", doc))
    steps = _steps(record)
    inner = doc.index(b'{"c"') + 1  # the node for b's object starts after its brace
    middle = doc.index(b'{"b"') + 1
    order = [s[2] for s in steps]
    assert inner in order and middle in order
    last_inner = max(i for i, o in enumerate(order) if o == inner)
    # The step of a's object that reads the key "d" starts at the comma after b's object.
    reads_d = next(
        i for i, s in enumerate(steps) if s[2] == middle and s[3] is not None and s[3] >= doc.index(b', "d"')
    )
    assert last_inner < reads_d


# ----- the pending result is part of the saved parse state -----


def _script_registry() -> Any:
    registry = pparse.default_registry().copy()
    registry.register_parser(script_module, script_parser)
    registry.register_type(ScriptState)
    return registry


@pytest.mark.parametrize("name", ["script-open-child", "script-open-nested", "script-ascend-open-child"])
def test_resume_from_saved_state_at_every_byte(name: str, tmp_path: Path) -> None:
    """Stop, save the parse as XML (resume fidelity), finish the file, load the XML, go on: the full tree."""
    from pparse_fixtures import deep

    case = SCRIPTS[name]
    registry = _script_registry()

    def parse(path: Path) -> Any:
        data = pparse.FileData(path=str(path))
        extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
        return extraction, script_parser()(extraction, "script").new_result_root()

    whole = tmp_path / "whole.script"
    whole.write_bytes(case.doc)
    _extraction, full = parse(whole)
    full.load()
    expected = deep(full)

    pending_seen = set()
    for cut in range(1, len(case.doc)):
        path = tmp_path / f"cut{cut}.script"
        path.write_bytes(case.doc[:cut])
        extraction, root = parse(path)
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        state = pparse.save_xml_string(extraction, fidelity="resume", registry=registry)
        pending_seen.update(re.findall(r'pending="(\w+)"', state))
        path.write_bytes(case.doc)
        resumed = pparse.load_xml(state.encode(), allow_append=True, registry=registry).results()["script"]
        resumed.load()
        assert deep(resumed) == expected, f"cut at {cut}"
    assert pending_seen == ({"ascend", "next"} if name == "script-ascend-open-child" else {"next"})


def test_saved_state_with_a_pending_result_validates_against_the_xsd(tmp_path: Path) -> None:
    etree = pytest.importorskip("lxml.etree")
    from importlib import resources

    path = tmp_path / "cut.script"
    path.write_bytes(b"a<b(")
    data = pparse.FileData(path=str(path))
    extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
    root = script_parser()(extraction, "script").new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    state = pparse.save_xml_string(extraction, fidelity="resume", registry=_script_registry())
    assert 'pending="next"' in state
    schema = etree.XMLSchema(etree.parse(str(resources.files("thirdparty.pparse.data") / "pparse-1.xsd")))
    schema.assertValid(etree.fromstring(state.encode()))


def test_an_unknown_pending_value_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "cut.script"
    path.write_bytes(b"a<b(")
    data = pparse.FileData(path=str(path))
    extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
    root = script_parser()(extraction, "script").new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    registry = _script_registry()
    state = pparse.save_xml_string(extraction, fidelity="resume", registry=registry)
    with pytest.raises(pparse.XmlImportError, match="pending"):
        pparse.load_xml(state.replace('pending="next"', 'pending="again"').encode(), registry=registry)
