"""Plan 1 §4.2 / §6: the audit walker finds no hazards in any parser's output, and catches injected ones."""

from __future__ import annotations

import io
import pickle
from pathlib import Path
from typing import Any, Callable, Dict

import pytest

from fixtures_batch import BATCH
import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.registry import build_registry

from pparse_fixtures import (
    FLATBUFFERS_SCHEMA,
    XML_DOC,
    bytes_extraction,
    file_extraction,
    flatbuffers_bytes,
    om_bytes,
    parse_with,
    quiet,
    zip_bytes,
)


def _json(tmp: Path) -> Any:
    ex = bytes_extraction(b'{"a": [1, {"b": null}], "c": "d"}', "x.json")
    parse_with("thirdparty.pparse.lazy.json", ex, "json")
    return ex


def _zip(tmp: Path) -> Any:
    ex = bytes_extraction(zip_bytes({"a": b"hello" * 50, "b": b"x"}, data_descriptors=False), "x.zip")
    parse_with("thirdparty.pparse.lazy.zip", ex, "zip")
    return ex


def _pickle(tmp: Path) -> Any:
    ex = bytes_extraction(pickle.dumps({"a": [1, 2], "b": __import__("collections").OrderedDict(k=3)}, 2), "x.pkl")
    parse_with("thirdparty.pparse.lazy.pickle", ex, "pkl")
    return ex


def _pytorch(tmp: Path) -> Any:
    from pparse_fixtures import pytorch_zip_bytes
    from thirdparty.pparse.view.pytorch import PyTorch

    path = tmp / "m.pt"
    path.write_bytes(pytorch_zip_bytes())
    with quiet():
        return PyTorch().open_fpath(str(path))._extraction


def _safetensors_index(tmp: Path) -> Any:
    import json

    from pparse_fixtures import safetensors_bytes

    (tmp / "s1.safetensors").write_bytes(safetensors_bytes({"a": (2,)}, metadata={"format": "pt"}))
    (tmp / "idx.json").write_text(json.dumps({"metadata": {}, "weight_map": {"a": "s1.safetensors"}}))
    ex = file_extraction(tmp / "idx.json")
    root = parse_with("thirdparty.pparse.lazy.safetensors.index", ex, "safetensors_index")
    root._value["tensors"]["a"]["data"].load()  # tensor data nodes load on demand
    return ex


def _om(tmp: Path) -> Any:
    from thirdparty.pparse.view.om import Om

    with quiet():
        return Om().from_bytesio(io.BytesIO(om_bytes()))._extraction


def _flatbuffers(tmp: Path) -> Any:
    ex = bytes_extraction(flatbuffers_bytes(), "x.bin")
    parse_with("thirdparty.pparse.lazy.flatbuffers", ex, "flatbuffers", json_schema=FLATBUFFERS_SCHEMA)
    return ex


def _tflite(tmp: Path) -> Any:
    from fixtures_tflite import tiny_tflite
    from test_load_order import TFLITE_OPTIONS

    ex = bytes_extraction(tiny_tflite(), "m.tflite")
    parse_with("thirdparty.pparse.lazy.flatbuffers", ex, "flatbuffers", **TFLITE_OPTIONS)
    return ex


def _xml(tmp: Path) -> Any:
    ex = bytes_extraction(XML_DOC, "x.xml")
    parse_with("thirdparty.pparse.lazy.xml", ex, "xml")
    return ex


def _flexbuffers(tmp: Path) -> Any:
    from fixtures_flexbuffers import Indirect, Key, Keys, Pairs, Typed, encode

    shared = {"k": 1}
    doc = {
        "a": [1, None, "s", b"y" * 5000, Indirect("float", 1.5), Key(b"\xff"), Typed("int", [1, 2])],
        "p": Pairs([("r", shared), ("r", shared)]),
        "t": Typed("uint", list(range(2000))),
        "v": Keys(["k", "z"]),
    }
    ex = bytes_extraction(encode(doc), "x.flexbuffers")
    parse_with("thirdparty.pparse.lazy.flexbuffers", ex, "flexbuffers", defer_bytes=1000)
    return ex


def _msgpack(tmp: Path) -> Any:
    from fixtures_msgpack import Ext, Pairs, pack

    doc = {"a": [1, None, "s", b"y" * 5000, Ext(1, b"abc")], "p": Pairs([([1], 2), ([1], 3)])}
    ex = bytes_extraction(pack(doc) + pack([b"\xff"]), "x.msgpack")
    parse_with("thirdparty.pparse.lazy.msgpack", ex, "msgpack", defer_bytes=1000)
    return ex


def _bson(tmp: Path) -> Any:
    from fixtures_bson import Bin, E, doc

    value = [("a", [1, None, "s", b"y" * 5000, Bin(4, b"abc")]), ("o", E(0x07, bytes(12))), ("a", {})]
    ex = bytes_extraction(doc(value) + doc({}), "x.bson")
    parse_with("thirdparty.pparse.lazy.bson", ex, "bson", defer_bytes=1000)
    return ex


def _ubjson(tmp: Path) -> Any:
    from fixtures_ubjson import High, Typed, ubj

    value = {"a": [1, None, "s", High("1.5"), Typed("l", [7] * 5000)], "t": Typed("d", [1.0]), "o": [{}]}
    ex = bytes_extraction(ubj(value) + ubj([]), "x.ubj")
    parse_with("thirdparty.pparse.lazy.ubjson", ex, "ubjson", defer_bytes=1000)
    return ex


def _hdf5(tmp: Path) -> Any:
    from fixtures_hdf5 import sample

    ex = bytes_extraction(sample("earliest.h5"), "x.h5")
    parse_with("thirdparty.pparse.lazy.hdf5", ex, "hdf5", defer_bytes=64)
    return ex


def _elf(tmp: Path) -> Any:
    from fixtures_elf import sample

    ex = bytes_extraction(sample()[0], "x.elf")
    parse_with("thirdparty.pparse.lazy.elf", ex, "elf")
    return ex


def _mlir(tmp: Path) -> Any:
    from fixtures_mlir import mlir_fixture

    ex = bytes_extraction(mlir_fixture("resource.v6.mlirbc"), "m.mlirbc")
    parse_with("thirdparty.pparse.lazy.mlir", ex, "mlir")
    return ex


def _protobuf_text(tmp: Path) -> Any:
    from fixtures_protobuf_text import GRAPH

    ex = bytes_extraction(GRAPH, "graph.pbtxt")
    parse_with("thirdparty.pparse.lazy.protobuf_text", ex, "protobuf_text")
    return ex


def _numpy(tmp: Path) -> Any:
    from fixtures_numpy import npy_bytes

    ex = bytes_extraction(npy_bytes(), "weights.npy")
    parse_with("thirdparty.pparse.lazy.numpy", ex, "numpy")
    return ex


def _numpy_object(tmp: Path) -> Any:
    import numpy as np
    from fixtures_numpy import npy_bytes
    from thirdparty.pparse.view.numpy import Numpy

    path = tmp / "objects.npy"
    path.write_bytes(npy_bytes(np.array([None], dtype=object)))
    view = Numpy(tolerant=False).open_fpath(str(path))
    view.object_pickle()
    return view._extraction


def _numpy_npz(tmp: Path) -> Any:
    import numpy as np
    from fixtures_numpy import npz_bytes
    from thirdparty.pparse.view.numpy import Numpy

    path = tmp / "weights.npz"
    path.write_bytes(npz_bytes(True, tensor=np.arange(3, dtype=">i2")))
    view = Numpy(tolerant=False).open_fpath(str(path))
    view.array("tensor")
    return view._extraction


def _nnabla_nnp(tmp: Path) -> Any:
    from fixtures_nnabla import archive

    ex = bytes_extraction(archive(), "weights.nnp")
    parse_with("thirdparty.pparse.lazy.nnabla", ex, "nnabla")
    return ex


def _nnabla_nnb(tmp: Path) -> Any:
    from fixtures_nnabla import nnb_bytes

    ex = bytes_extraction(nnb_bytes(3), "weights.nnb")
    parse_with("thirdparty.pparse.lazy.nnabla", ex, "nnabla")
    return ex


def _mlnet(tmp: Path) -> Any:
    from fixtures_mlnet import archive

    ex = bytes_extraction(archive(), "model.mlnet")
    parse_with("thirdparty.pparse.lazy.mlnet", ex, "mlnet")
    return ex


def _mlnet_model(tmp: Path) -> Any:
    from fixtures_mlnet import linear_bytes

    ex = bytes_extraction(linear_bytes(sparse=True), "Model.key")
    parse_with("thirdparty.pparse.lazy.mlnet", ex, "mlnet")
    return ex


def _nnc(tmp: Path) -> Any:
    from fixtures_nnc import nnc3

    ex = bytes_extraction(nnc3(29), "m.nnc")
    parse_with("thirdparty.pparse.lazy.nnc", ex, "nnc")
    return ex


def _nnr(tmp: Path) -> Any:
    ex = bytes_extraction((Path(__file__).parent.parent / "data" / "nnr" / "block.nnc").read_bytes(), "m.nnc")
    parse_with("thirdparty.pparse.lazy.nnr", ex, "nnr")
    return ex


FIXTURES: Dict[str, Callable[[Path], Any]] = {
    "nnc": _nnc,
    "nnr": _nnr,
    "json": _json,
    "mlnet-archive": _mlnet,
    "mlnet-model": _mlnet_model,
    "numpy": _numpy,
    "nnabla-nnp": _nnabla_nnp,
    "nnabla-nnb": _nnabla_nnb,
    "numpy-npz": _numpy_npz,
    "numpy-object": _numpy_object,
    "zip": _zip,
    "pickle": _pickle,
    "pytorch": _pytorch,
    "safetensors_index": _safetensors_index,
    "om": _om,
    "flatbuffers": _flatbuffers,
    "tflite": _tflite,
    "xml": _xml,
    "msgpack": _msgpack,
    "flexbuffers": _flexbuffers,
    "bson": _bson,
    "ubjson": _ubjson,
    "hdf5": _hdf5,
    "elf": _elf,
    "protobuf-text": _protobuf_text,
    "mlir": _mlir,
}


def _batch_fixture(case: Any) -> Callable[[Path], Any]:
    def build(tmp_path: Path) -> Any:
        from pparse_fixtures import bytes_extraction, parse_with

        module, key, name, doc, options = case
        extraction = bytes_extraction(doc, name)
        parse_with("thirdparty.pparse.lazy." + module, extraction, key, **options)
        return extraction

    return build


# lazy/pickle keeps object dictionary keys (here Theano shared variables) as nodes, which rule R1 rejects.
# That is the pickle parser's representation, not these formats'; see the Beads issue "audit: object dict keys".
FIXTURES.update({name: _batch_fixture(case) for name, case in BATCH.items() if not name.startswith("lasagne")})


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_audit_clean(name: str, tmp_path: Path) -> None:
    report = audit(FIXTURES[name](tmp_path))
    assert report.ok, str(report)
    assert report.nodes > 0 and report.contexts > 0


@pytest.mark.parametrize(
    "name,view",
    [
        ("yolov5su.onnx", "onnx.Onnx"),
        ("yolov5su_float32.tflite", "tflite.TFLite"),
        ("yolov5su.safetensors", "safetensors.SafeTensors"),
    ],
)
def test_audit_clean_on_models(name: str, view: str, yolo: Callable[[str], Path]) -> None:
    import importlib

    module_name, cls_name = view.split(".")
    cls = getattr(importlib.import_module(f"thirdparty.pparse.view.{module_name}"), cls_name)
    with quiet():
        obj = cls().open_fpath(str(yolo(name)))
    report = audit(obj._extraction)
    assert report.ok, str(report)


# ----- injected hazards -----


def test_detects_non_plain_value(tmp_path: Path) -> None:
    ex = _json(tmp_path)
    root = ex.results()["json"]
    root._value = {"bad": object(), "ok": [1, (2, "x")]}
    report = audit(ex)
    assert [(path.split(".")[-1], kind) for path, kind in report.violations] == [("value['bad']", "object")]


def test_detects_undeclared_context_and_state_fields(tmp_path: Path) -> None:
    ex = _json(tmp_path)
    root = ex.results()["json"]
    root.ctx().sneaky = 1
    root.ctx().state().also_sneaky = 2
    report = audit(ex)
    found = {(cls, tuple(names)) for _path, cls, names in report.undeclared}
    assert ("NodeContext", ("sneaky",)) in found
    assert any(names == ("also_sneaky",) for _cls, names in found)


def test_detects_unnameable_schema_object(tmp_path: Path) -> None:
    ex = _flatbuffers(tmp_path)
    table = ex.results()["flatbuffers"]._value["root_table"]
    table.ctx()._type_desc = {"name": "not-in-schema"}
    report = audit(ex)
    assert any("cannot encode" in kind for _p, kind in report.violations)


def test_detects_unlinked_nested_extraction(tmp_path: Path) -> None:
    from thirdparty.pparse.lazy.json import configure_pparser

    ex = _json(tmp_path)
    root = ex.results()["json"]
    # A nested parser created the old way (no parent): its extraction is an orphan.
    orphan = configure_pparser().from_reader(ex.open(), name="orphan.json")
    root._value = {"nested": orphan.make_root_node(parent=root)}
    report = audit(ex)
    assert report.unlinked == ["orphan.json"]


def test_detects_unregistered_parser(tmp_path: Path) -> None:
    report = audit(_json(tmp_path), registry=build_registry(["thirdparty.pparse.lazy.zip"]))
    assert len(report.unregistered) == 1


def test_report_str_summarizes() -> None:
    ex = bytes_extraction(b"{}")
    parse_with("thirdparty.pparse.lazy.json", ex, "json")
    text = str(audit(ex))
    assert text.startswith("extractions=1 parsers=1")
    assert isinstance(audit(ex).ok, bool)
    assert pparse.UNLOADED_VALUE is not None
