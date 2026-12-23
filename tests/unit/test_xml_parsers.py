"""Plan 2 §11 Phase 3/4 and §12 invariants 1, 2 and 5, for every parser and fidelity."""

from __future__ import annotations

import collections
import json
import os
import pickle
import zipfile
from pathlib import Path
from typing import Any, Callable, List

import pytest
from fixtures_bson import doc as bson_doc
from fixtures_msgpack import pack
from fixtures_hdf5 import sample as hdf5_sample
from fixtures_keras import sample as keras_sample
from fixtures_ubjson import ubj
from fixtures_batch import BATCH

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.registry import BUILTIN_PARSER_MODULES

from pparse_fixtures import XML_DOC, deep, pytorch_zip_bytes, quiet, roundtrip, zip_bytes
from test_audit import FIXTURES
from test_load_order import CASES, ONNX_OPTIONS

FIDELITIES = ("index", "values", "resume")


@pytest.mark.parametrize("fidelity", FIDELITIES)
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_idempotent_and_equivalent(name: str, fidelity: str, tmp_path: Path) -> None:
    extraction = FIXTURES[name](tmp_path)
    first, imported, second = roundtrip(extraction, fidelity=fidelity)

    # Invariant 1: save(load(save(x))) == save(x)
    assert first == second
    # Invariant 2: fully loading the import gives the same values as the original.
    original = {k: deep(v) for k, v in extraction.root().results().items()}
    assert {k: deep(v) for k, v in imported.results().items()} == original
    # The imported extraction tree has the same shape and provenance kinds.
    walk = lambda ex: [(ex.name(), type(ex.provenance()).__name__)] + [x for c in ex.children() for x in walk(c)]  # noqa: E731
    assert walk(imported) == walk(extraction.root())


def test_fidelity_levels_differ_as_documented(tmp_path: Path) -> None:
    extraction = FIXTURES["pytorch"](tmp_path)
    index = pparse.save_xml_string(extraction, fidelity="index")
    values = pparse.save_xml_string(extraction, fidelity="values")
    resume = pparse.save_xml_string(extraction, fidelity="resume")
    assert len(index) <= len(values) < len(resume)
    assert "<context" not in index and "<context" not in values and "<context" in resume
    assert "<init" in index  # re-parse snapshots are kept at every level


def test_index_fidelity_unloads_expensive_values_and_reparses() -> None:
    from pparse_fixtures import bytes_extraction, parse_with

    text = "x" * 1000
    extraction = bytes_extraction(json.dumps({"long": text, "short": 1}).encode(), "d.json")
    parse_with("thirdparty.pparse.lazy.json", extraction, "json")
    index = pparse.save_xml_string(extraction, fidelity="index")
    values = pparse.save_xml_string(extraction, fidelity="values")
    assert text in values and text not in index

    imported = pparse.load_xml(index.encode()).results()["json"]
    inner = imported.value  # the object node was written unloaded ...
    assert inner._value is pparse.UNLOADED_VALUE
    assert inner.value == {"long": text, "short": 1}  # ... and re-parses on access


def test_every_registered_parser_has_a_format_version() -> None:
    registry = pparse.default_registry()
    bumped = {"thirdparty.pparse.lazy.zip": 2}  # entries on DerivedData (PLAN-checkpoints-3-paths §7)
    for module in BUILTIN_PARSER_MODULES:
        assert registry.parser_format_version(module) == bumped.get(module, 1)


@pytest.mark.parametrize(
    "name,view",
    [
        ("yolov5su.onnx", "onnx.Onnx"),
        ("yolov5su_float32.tflite", "tflite.TFLite"),
        ("yolov5su.safetensors", "safetensors.SafeTensors"),
        ("yolov5su.pt", "pytorch.PyTorch"),
    ],
)
@pytest.mark.parametrize("fidelity", FIDELITIES)
def test_models_round_trip(name: str, view: str, fidelity: str, yolo: Callable[[str], Path]) -> None:
    import importlib

    module_name, cls_name = view.split(".")
    cls = getattr(importlib.import_module(f"thirdparty.pparse.view.{module_name}"), cls_name)
    with quiet():
        obj = cls().open_fpath(str(yolo(name)))
    first, _imported, second = roundtrip(obj._extraction, fidelity=fidelity)
    assert first == second


# ----- Phase 4: resume a parse that stopped on truncated data -----


def _resume_cases() -> List[Any]:
    doc_json = json.dumps(
        {"alpha": [1, 2, {"beta": "a long string value", "n": None}], "g": {"d": [True, False, 123456, -1.5e3]}}
    ).encode()
    doc_pkl = pickle.dumps({"a": [1, 2, (3, 4, 5, 6)], "b": collections.OrderedDict(k="v" * 40), "c": 2**70}, 2)
    doc_zip = zip_bytes({"a": b"hello" * 60, "b": b"xyz" * 30}, zipfile.ZIP_DEFLATED, data_descriptors=False)
    return [
        ("thirdparty.pparse.lazy.json", "json", doc_json),
        ("thirdparty.pparse.lazy.msgpack", "msgpack", CASES["msgpack-ext"].doc),
        ("thirdparty.pparse.lazy.msgpack", "msgpack", pack({"alpha": [1, 2, {"beta": "a long string value" * 4}], "g": b"x" * 90})),
        ("thirdparty.pparse.lazy.bson", "bson", bson_doc({"alpha": [1, {"beta": "a long string value" * 4}], "g": b"x" * 90})),
        ("thirdparty.pparse.lazy.ubjson", "ubjson", ubj({"alpha": [1, {"beta": "a long string value" * 4}], "g": "x" * 90})),
        ("thirdparty.pparse.lazy.hdf5", "hdf5", hdf5_sample("compact.h5")),
        ("thirdparty.pparse.lazy.hdf5", "hdf5", hdf5_sample("earliest.h5")),
        ("thirdparty.pparse.lazy.hdf5", "hdf5", hdf5_sample("new-latest.h5")),
        ("thirdparty.pparse.lazy.keras", "keras", keras_sample("seq.keras")),
        ("thirdparty.pparse.lazy.keras", "keras", keras_sample("seq-legacy.h5")),
        ("thirdparty.pparse.lazy.pickle", "pkl", doc_pkl),
        ("thirdparty.pparse.lazy.zip", "zip", doc_zip),
        ("thirdparty.pparse.lazy.pytorch", "pt", pytorch_zip_bytes()),
        ("thirdparty.pparse.lazy.xml", "xml", XML_DOC),
        (
            "thirdparty.pparse.lazy.xml",
            "xml",
            b'<?xml version="1.0"?>\n<!-- c --><a x="1" y="two"><b><![CDATA[<d>]]></b><?pi z?>tail</a>\n',
        ),
        ("thirdparty.pparse.lazy.protobuf", "onnx", CASES["onnx"].doc),
        ("thirdparty.pparse.lazy.gguf", "gguf", CASES["gguf"].doc),
        ("thirdparty.pparse.lazy.numpy", "numpy", CASES["numpy-npy"].doc),
        ("thirdparty.pparse.lazy.mlnet", "mlnet", CASES["mlnet-archive"].doc),
        ("thirdparty.pparse.lazy.mlnet", "mlnet", CASES["mlnet-model"].doc),
        ("thirdparty.pparse.lazy.nnabla", "nnabla", CASES["nnabla-nnb"].doc),
        ("thirdparty.pparse.lazy.nnabla", "nnabla", CASES["nnabla-nnp"].doc),
        ("thirdparty.pparse.lazy.numpy", "numpy", CASES["numpy-npz"].doc),
        ("thirdparty.pparse.lazy.paddle.tensors", "paddle_tensors", CASES["paddle-tensors"].doc),
        ("thirdparty.pparse.lazy.mlir", "mlir", CASES["mlir"].doc),
        ("thirdparty.pparse.lazy.cuda_fatbin", "cuda-fatbin", CASES["cuda-fatbin"].doc),
        ("thirdparty.pparse.lazy.pe", "pe", CASES["pe"].doc),
        ("thirdparty.pparse.lazy.macho", "macho", CASES["macho"].doc),
        *[("thirdparty.pparse.lazy." + m, k, d) for m, k, _f, d, o in BATCH.values() if not o],
    ]


def _parse_file(path: Path, module: str, key: str) -> Any:
    data = pparse.FileData(path=str(path))
    extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
    options = ONNX_OPTIONS if key == "onnx" else {}
    root = pparse.default_registry().parser(module)(**options)(extraction, key).new_result_root()
    return extraction, root


@pytest.mark.parametrize("module,key,doc", _resume_cases(), ids=lambda v: v if isinstance(v, str) else "")
def test_resume_truncated_against_completed_file(
    module: str, key: str, doc: bytes, tmp_path: Path
) -> None:
    full = tmp_path / "full" / "data.bin"
    full.parent.mkdir()
    full.write_bytes(doc)
    _ex, expected_root = _parse_file(full, module, key)
    expected_root.load()
    expected = deep(expected_root)

    cuts = sorted(set(range(1, len(doc), max(1, len(doc) // 25))))
    for cut in cuts:
        part = tmp_path / f"part{cut}" / "data.bin"
        part.parent.mkdir()
        part.write_bytes(doc[:cut])
        extraction, root = _parse_file(part, module, key)
        try:
            root.load()
        except pparse.EndOfDataException:
            pass

        xml_path = tmp_path / f"state{cut}.xml"
        pparse.save_xml(extraction, xml_path, fidelity="resume")
        imported = pparse.load_xml(xml_path, path_map={str(part.parent): str(full.parent)}, allow_append=True)
        resumed = imported.results()[key]
        resumed.load()
        assert deep(resumed) == expected, f"cut at {cut} of {len(doc)}"


def test_resume_truncated_json_at_every_byte(tmp_path: Path) -> None:
    doc = json.dumps({"a": [1, 22, {"b": "text", "n": None}], "c": {"d": [True, 3.25e2]}}).encode()
    for cut in range(2, len(doc)):
        path = tmp_path / "doc.json"
        path.write_bytes(doc[:cut])
        extraction, root = _parse_file(path, "thirdparty.pparse.lazy.json", "json")
        try:
            root.load()
        except pparse.EndOfDataException:
            pass
        state = pparse.save_xml_string(extraction, fidelity="resume")
        path.write_bytes(doc)  # the file is completed in place
        resumed = pparse.load_xml(state.encode(), allow_append=True).results()["json"]
        resumed.load()
        from pparse_fixtures import unwrap

        assert unwrap(resumed) == json.loads(doc), f"cut at {cut}"


def test_resume_without_allow_append_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "doc.json"
    path.write_bytes(b'{"a": [1, 2')
    extraction, root = _parse_file(path, "thirdparty.pparse.lazy.json", "json")
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    state = pparse.save_xml_string(extraction, fidelity="resume")
    path.write_bytes(b'{"a": [1, 2]}')
    with pytest.raises(pparse.XmlVerifyError, match="length"):
        pparse.load_xml(state.encode())
    os.remove(path)
