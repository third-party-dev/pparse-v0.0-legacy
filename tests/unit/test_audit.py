"""Plan 1 §4.2 / §6: the audit walker finds no hazards in any parser's output, and catches injected ones."""

from __future__ import annotations

import io
import pickle
from pathlib import Path
from typing import Any, Callable, Dict

import pytest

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


def _protobuf_text(tmp: Path) -> Any:
    from fixtures_protobuf_text import GRAPH

    ex = bytes_extraction(GRAPH, "graph.pbtxt")
    parse_with("thirdparty.pparse.lazy.protobuf_text", ex, "protobuf_text")
    return ex


FIXTURES: Dict[str, Callable[[Path], Any]] = {
    "json": _json,
    "zip": _zip,
    "pickle": _pickle,
    "pytorch": _pytorch,
    "safetensors_index": _safetensors_index,
    "om": _om,
    "flatbuffers": _flatbuffers,
    "xml": _xml,
    "msgpack": _msgpack,
    "flexbuffers": _flexbuffers,
    "bson": _bson,
    "ubjson": _ubjson,
    "hdf5": _hdf5,
    "elf": _elf,
    "protobuf-text": _protobuf_text,
}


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
