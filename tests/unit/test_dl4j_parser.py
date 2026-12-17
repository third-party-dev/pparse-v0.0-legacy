"""DL4J parser tests: probe, layout, tensors, truncation, hostile input, audit, XML round trip, real samples.

Real zips (Netron test models, weights stripped) are skipped unless ``PPARSE_DL4J_SAMPLES`` names their directory.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy
import pytest
from fixtures_dl4j import MLP_PARAMS, dl4j_zip, layer, mlp_config, nd4j_array
from pparse_fixtures import bytes_extraction, file_extraction, parse_with, quiet, roundtrip, zip_bytes

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.dl4j import MODULE, meta, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.dl4j import Dl4j

REAL = os.environ.get("PPARSE_DL4J_SAMPLES")
# name -> (parameter count, tensor count): measured on the public samples (FORMAT-dl4j.md test vectors)
REAL_VECTORS = {
    "nasnetmobile_dl4j_inference.v1.zip": (5326716, 966),
    "tiny-yolo-voc_dl4j_inference.v2.zip": (15867885, 42),
    "unet_dl4j_segment_inference.v1.zip": (31466753, 134),
    "xception_dl4j_inference.v2.zip": (22910480, 202),
}


def parse(blob: bytes):
    return parse_with(MODULE, bytes_extraction(blob, "m.zip"), "dl4j")


def sample_of(blob: bytes) -> ProbeInput:
    return ProbeInput("m.zip", "m.zip", len(blob), blob[:65536], blob[-4096:] if len(blob) > 65536 else b"")


def test_array_header_legacy_and_wide() -> None:
    for alloc in ("JAVACPP", "HEAP", "LONG_SHAPE", "MIXED_DATA_TYPES"):
        h = meta.parse_array_header(nd4j_array([1.0, 2.0], alloc=alloc))
        assert (h["shape"], h["count"], h["dtype"], h["order"]) == ([1, 2], 2, "F32", "c")
        assert h["shape_type"] == ("INT" if alloc in meta.NARROW_ALLOC else "LONG")
    assert meta.parse_array_header(nd4j_array([1.0], dtype="DOUBLE"))["elem_size"] == 8


def test_array_header_rejects_garbage() -> None:
    good = nd4j_array([1.0])
    with pytest.raises(ValueError):
        meta.parse_array_header(b"\x00\x03ABC" + b"\x00" * 60)
    with pytest.raises(meta.NeedMore):
        meta.parse_array_header(good[:20])
    bad = bytearray(good)
    bad[good.index(b"INT") + 3 + 3] = 9      # rank no longer matches the shape-info length
    with pytest.raises(ValueError):
        meta.parse_array_header(bytes(bad))


def test_probe() -> None:
    assert probe(sample_of(dl4j_zip())).rank == Rank.STRUCTURE
    assert probe(sample_of(zip_bytes({"configuration.json": b"{}"}))) is None
    assert probe(sample_of(b"not a zip")) is None
    assert probe(sample_of(dl4j_zip(updater=True))).reason.endswith("updaterState.bin")


def test_layout_and_tensors() -> None:
    root = parse(dl4j_zip())
    v = root._value
    assert v["metadata"]["kind"] == "MultiLayerNetwork" and v["metadata"]["parameter_count"] == MLP_PARAMS
    names = list(v["tensor_info"])
    assert names == ["conv.b", "conv.W", "bn.gamma", "bn.beta", "bn.mean", "bn.var", "fc.W", "fc.b"]
    assert v["tensor_info"]["conv.W"]["shape"] == [2, 1, 3, 3]
    assert v["diagnostics"] == []
    assert v["tensors"]["fc.b"].value == struct.pack(">3f", *map(float, range(MLP_PARAMS - 3, MLP_PARAMS)))


def test_view_numpy() -> None:
    view = Dl4j()
    view.from_bytesio(__import__("io").BytesIO(dl4j_zip()))
    assert view.complete
    w = view.tensor("fc.W").as_numpy()
    assert w.shape == (4, 3)
    flat = numpy.arange(MLP_PARAMS - 15, MLP_PARAMS - 3, dtype=">f4")
    assert (w == flat.reshape((4, 3), order="F")).all()
    assert view.tensor("conv.W").get_type() == "F32"


def test_size_mismatch_yields_no_tensors() -> None:
    root = parse(dl4j_zip(params=[0.0] * (MLP_PARAMS + 1)))
    assert root._value["tensor_info"] == {}
    assert "add up" in root._value["diagnostics"][0]


def test_unknown_layer_is_diagnosed() -> None:
    cfg = mlp_config()
    cfg["confs"].append({"layer": layer("GravesLSTM", nin=1, nout=1)})
    root = parse(dl4j_zip(config=cfg))
    assert root._value["tensor_info"] == {} and "no parameter layout rule" in root._value["diagnostics"][0]


def test_stripped_weights_keep_metadata() -> None:
    blob = zip_bytes({"configuration.json": __import__("json").dumps(mlp_config()).encode(),
                      "coefficients.bin": nd4j_array(None, count=MLP_PARAMS)})
    root = parse(blob)
    v = root._value
    assert len(v["tensor_info"]) == 8 and v["tensors"] == {}
    assert v["arrays"]["coefficients.bin"]["complete"] is False
    assert any(r["kind"] == "missing" for r in v["regions"])


def test_computation_graph_order() -> None:
    cfg = {
        "networkInputs": ["in"], "networkOutputs": ["b"],
        "vertices": {
            "b": {"@class": "org.deeplearning4j.nn.conf.graph.LayerVertex",
                  "layerConf": {"layer": layer("DenseLayer", nin=2, nout=1, hasBias=False)}},
            "a": {"@class": "org.deeplearning4j.nn.conf.graph.LayerVertex",
                  "layerConf": {"layer": layer("DenseLayer", nin=1, nout=2, hasBias=False)}},
        },
        "topologicalOrderStr": ["in", "a", "b"],
    }
    root = parse(dl4j_zip(params=[1.0, 2.0, 3.0, 4.0], config=cfg))
    assert list(root._value["tensor_info"]) == ["a.W", "b.W"]
    assert root._value["metadata"]["layer_order_source"] == "topologicalOrderStr"


def test_hostile_header_is_recorded() -> None:
    blob = zip_bytes({"configuration.json": b"{}", "coefficients.bin": b"\x00\x07JAVACPP" + b"\x7f" * 40})
    root = parse(blob)
    assert "error" in root._value["arrays"]["coefficients.bin"]
    assert root._value["config"]["kind"] == "unknown"
    blob = zip_bytes({"configuration.json": b"[" * 100000, "coefficients.bin": nd4j_array([1.0])})
    assert parse(blob)._value["config"]["kind"] == "unknown"


def test_not_dl4j_zip() -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        parse(zip_bytes({"a.txt": b"x"}))


def test_truncation_never_raises_wrongly() -> None:
    blob = dl4j_zip()
    for cut in range(0, len(blob), 7):
        try:
            with quiet():
                parse_with(MODULE, bytes_extraction(blob[:cut], "m.zip"), "dl4j")
        except (pparse.EndOfDataException, pparse.UnsupportedFormatException):
            pass


def test_audit_and_xml_roundtrip() -> None:
    extraction = bytes_extraction(dl4j_zip(), "m.zip")
    parse_with(MODULE, extraction, "dl4j")
    report = audit(extraction)
    assert report.ok, report.__dict__
    first, imported, second = roundtrip(extraction)
    assert first == second


@pytest.mark.skipif(not REAL, reason="PPARSE_DL4J_SAMPLES not set")
@pytest.mark.parametrize("name", sorted(REAL_VECTORS))
def test_real_samples(name: str) -> None:
    path = Path(REAL) / name
    if not path.exists():
        pytest.skip(f"{name} absent")
    root = parse_with(MODULE, file_extraction(path), "dl4j")
    count, tensors = REAL_VECTORS[name]
    v = root._value
    assert v["metadata"]["parameter_count"] == count and len(v["tensor_info"]) == tensors
    assert v["diagnostics"] == []
