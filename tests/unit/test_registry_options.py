"""Plan 1 §2 (parser options) and §3 (type registry)."""

from __future__ import annotations

from typing import Any, Dict

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.registry import BUILTIN_PARSER_MODULES, TypeRegistry, build_registry

from pparse_fixtures import FLATBUFFERS_SCHEMA, bytes_extraction

# Options each parser accepts, as a user (or an XML import) would pass them.
OPTIONS: Dict[str, Dict[str, Any]] = {
    "thirdparty.pparse.lazy.mediapipe": {},
    "thirdparty.pparse.lazy.mslite": {},
    "thirdparty.pparse.lazy.tnn": {},
    "thirdparty.pparse.lazy.vnnmodel": {},
    "thirdparty.pparse.lazy.cambricon": {},
    "thirdparty.pparse.lazy.tf": {},
    "thirdparty.pparse.lazy.ncnn": {},
    "thirdparty.pparse.lazy.torch7": {"long_size": 4},
    "thirdparty.pparse.lazy.ncnn.weights": {"find_param": False},
    "thirdparty.pparse.lazy.uff": {},
    "thirdparty.pparse.lazy.cntk": {},
    "thirdparty.pparse.lazy.sklearn": {},
    "thirdparty.pparse.lazy.megengine": {},
    "thirdparty.pparse.lazy.tengine": {},
    "thirdparty.pparse.lazy.kmodel": {},
    "thirdparty.pparse.lazy.dlc": {},
    "thirdparty.pparse.lazy.espdl": {},
    "thirdparty.pparse.lazy.dot": {},
    "thirdparty.pparse.lazy.lasagne": {},
    "thirdparty.pparse.lazy.transformers": {},
    "thirdparty.pparse.lazy.flax": {},
    "thirdparty.pparse.lazy.coreml": {},
    "thirdparty.pparse.lazy.qnn": {},
    "thirdparty.pparse.lazy.openvino": {},
    "thirdparty.pparse.lazy.barracuda": {},
    "thirdparty.pparse.lazy.espresso": {},
    "thirdparty.pparse.lazy.catboost": {},
    "thirdparty.pparse.lazy.paddle_lite": {},
    "thirdparty.pparse.lazy.imgdnn": {},
    "thirdparty.pparse.lazy.lightgbm": {},
    "thirdparty.pparse.lazy.json": {},
    "thirdparty.pparse.lazy.acuity": {},
    "thirdparty.pparse.lazy.tosa_json": {},
    "thirdparty.pparse.lazy.zip": {},
    "thirdparty.pparse.lazy.gzip": {},
    "thirdparty.pparse.lazy.tar": {},
    "thirdparty.pparse.lazy.bzip2": {},
    "thirdparty.pparse.lazy.xz": {},
    "thirdparty.pparse.lazy.zlib": {},
    "thirdparty.pparse.lazy.lz4": {},
    "thirdparty.pparse.lazy.sevenzip": {},
    "thirdparty.pparse.lazy.rar": {"max_sfx": 4096},
    "thirdparty.pparse.lazy.pickle": {"keep_history": False},
    "thirdparty.pparse.lazy.pytorch": {},
    "thirdparty.pparse.lazy.safetensors": {},
    "thirdparty.pparse.lazy.safetensors.index": {},
    "thirdparty.pparse.lazy.protobuf_text": {},
    "thirdparty.pparse.lazy.tfrecord": {"max_record_bytes": 1048576, "checksum_bytes": 16384},
    "thirdparty.pparse.lazy.tf_table": {"max_block_bytes": 1048576},
    "thirdparty.pparse.lazy.tensorstore_ocdbt": {"max_object_bytes": 1048576, "max_decoded_bytes": 1048576},
    "thirdparty.pparse.lazy.xgboost": {},
    "thirdparty.pparse.lazy.zarr": {"max_metadata_bytes": 16384},
    "thirdparty.pparse.lazy.java_serialization": {"collection_profile": True, "max_records": 10000},
    "thirdparty.pparse.lazy.protobuf": {
        "ext_list": [".onnx"],
        "init_msgtype": ".onnx.ModelProto",
        "pkg_namespace": "thirdparty.pparse.data",
        "relative_path": "proto/onnx.pb",
    },
    "thirdparty.pparse.lazy.om": {},
    "thirdparty.pparse.lazy.nnc": {},
    "thirdparty.pparse.lazy.nnr": {},
    "thirdparty.pparse.lazy.flatbuffers": {"ext_list": [".tflite"], "json_schema": FLATBUFFERS_SCHEMA},
    "thirdparty.pparse.lazy.gguf": {},
    "thirdparty.pparse.lazy.darknet": {},
    "thirdparty.pparse.lazy.paddle.tensors": {},
    "thirdparty.pparse.lazy.paddle": {},
    "thirdparty.pparse.lazy.darknet.cfg": {},
    "thirdparty.pparse.lazy.xml": {},
    "thirdparty.pparse.lazy.msgpack": {"defer_bytes": 64},
    "thirdparty.pparse.lazy.flexbuffers": {"defer_bytes": 64, "max_nodes": 100},
    "thirdparty.pparse.lazy.bson": {"defer_bytes": 64},
    "thirdparty.pparse.lazy.ubjson": {"defer_bytes": 64},
    "thirdparty.pparse.lazy.hdf5": {"defer_bytes": 64},
    "thirdparty.pparse.lazy.keras": {},
    "thirdparty.pparse.lazy.elf": {},
    "thirdparty.pparse.lazy.mlir": {},
    "thirdparty.pparse.lazy.dl4j": {},
    "thirdparty.pparse.lazy.numpy": {},
    "thirdparty.pparse.lazy.mlnet": {"encoding": "archive"},
    "thirdparty.pparse.lazy.nnabla": {"encoding": "text", "companions": True},
    "thirdparty.pparse.lazy.nnabla.binary": {},
    "thirdparty.pparse.lazy.bigdl": {},
    "thirdparty.pparse.lazy.bigdl.weights": {},
    "thirdparty.pparse.lazy.tensorrt": {"inspect_payload": True},
    "thirdparty.pparse.lazy.cuda_fatbin": {},
    "thirdparty.pparse.lazy.hailo": {"encoding": "hef"},
    "thirdparty.pparse.lazy.onednn": {},
    "thirdparty.pparse.lazy.nnef": {"encoding": "graph"},
    "thirdparty.pparse.lazy.macho": {},
    "thirdparty.pparse.lazy.pe": {},
    "thirdparty.pparse.lazy.jax_export": {},
    "thirdparty.pparse.lazy.litertlm": {},
    "thirdparty.pparse.lazy.mxnet": {},
    "thirdparty.pparse.lazy.tvm": {"blob": True},
    "thirdparty.pparse.lazy.rknn": {},
}


def test_default_registry_has_every_builtin_parser() -> None:
    registry = pparse.default_registry()
    assert registry.parsers() == sorted(BUILTIN_PARSER_MODULES)
    assert set(OPTIONS) == set(BUILTIN_PARSER_MODULES)


@pytest.mark.parametrize("module_name", sorted(OPTIONS))
def test_options_round_trip(module_name: str) -> None:
    registry = pparse.default_registry()
    options = OPTIONS[module_name]

    parser = registry.parser(module_name)(**options)(bytes_extraction(b""), "p")
    assert parser.module() == module_name
    assert parser.options() == options

    # options() alone rebuilds an equivalent parser.
    rebuilt = registry.parser(parser.module())(**parser.options())(bytes_extraction(b""), "p")
    assert rebuilt.options() == parser.options()
    assert type(rebuilt).match_extension("x.tflite") == type(parser).match_extension("x.tflite")
    assert sorted(rebuilt._all_states) == sorted(parser._all_states)


def test_options_rebuild_derived_schema() -> None:
    from thirdparty.pparse.lazy.protobuf import configure_pparser

    options = OPTIONS["thirdparty.pparse.lazy.protobuf"]
    a = configure_pparser(**options)(bytes_extraction(b""))
    b = configure_pparser(**a.options())(bytes_extraction(b""))
    assert sorted(a.schema.db) == sorted(b.schema.db)
    assert ".onnx.ModelProto" in b.schema.db


def test_flatbuffers_schema_resource_option() -> None:
    from thirdparty.pparse.lazy.flatbuffers import configure_pparser

    parser = configure_pparser(pkg_namespace="thirdparty.pparse.data", relative_path="fbs/tflite/schema.json")(
        bytes_extraction(b"")
    )
    assert parser.schema.root_table_name == "tflite.Model"


@pytest.mark.parametrize(
    "bad",
    [
        {"x": object()},
        {"x": [1, object()]},
        {"x": {"k": {1, 2}}},
        {"x": {1: "non-str keys are fine"}, "y": __import__("io").BytesIO()},
    ],
)
def test_non_plain_options_rejected(bad: Dict[str, Any]) -> None:
    from thirdparty.pparse.lazy.json import configure_pparser

    with pytest.raises(TypeError):
        configure_pparser(**bad)


def test_parser_registers_itself_on_its_extraction() -> None:
    from thirdparty.pparse.lazy.json import configure_pparser

    extraction = bytes_extraction(b"{}")
    parser = configure_pparser()(extraction, "j")
    assert extraction.parsers() == {"j": parser}
    with pytest.raises(ValueError):
        configure_pparser()(extraction, "j")


def test_new_result_root_registers_result() -> None:
    from thirdparty.pparse.lazy.json import configure_pparser

    extraction = bytes_extraction(b"{}")
    root = configure_pparser()(extraction, "j").new_result_root()
    assert extraction.results() == {"j": root}


# ----- registry -----


def test_registry_lookups_and_errors() -> None:
    registry = pparse.default_registry()
    assert registry.type("FileData") is pparse.FileData
    assert registry.type("thirdparty.pparse.lib.data.FileData") is pparse.FileData
    assert registry.name_of(pparse.FileData) == "thirdparty.pparse.lib.data.FileData"
    assert registry.type("Node", base=pparse.Node) is pparse.Node

    with pytest.raises(pparse.RegistryError, match="not registered"):
        registry.type("builtins.eval")
    with pytest.raises(pparse.RegistryError):
        registry.type("FileData", base=pparse.Node)
    with pytest.raises(pparse.RegistryError, match="known parsers"):
        registry.parser("thirdparty.pparse.lazy.nope")
    with pytest.raises(pparse.RegistryError):
        registry.name_of(dict)


def test_registry_conflicts_and_copy() -> None:
    registry = TypeRegistry()
    registry.register_type(pparse.FileData, "Data")
    with pytest.raises(ValueError):
        registry.register_type(pparse.BytesIoData, "Data")

    copy = registry.copy()
    copy.register_type(pparse.BytesIoData)
    assert copy.has_type("thirdparty.pparse.lib.data.BytesIoData")
    assert not registry.has_type("thirdparty.pparse.lib.data.BytesIoData")


def test_build_registry_subset() -> None:
    registry = build_registry(["thirdparty.pparse.lazy.json"])
    assert registry.parsers() == ["thirdparty.pparse.lazy.json"]
    assert registry.has_type("NodeContext")


def test_package_classes_are_registered() -> None:
    from thirdparty.pparse.lazy.json.node import NodeContext as JsonContext
    from thirdparty.pparse.lazy.pickle.node import NodeVmContext, ReduceNode

    registry = pparse.default_registry()
    for cls in (JsonContext, NodeVmContext, ReduceNode):
        assert registry.type(registry.name_of(cls)) is cls
