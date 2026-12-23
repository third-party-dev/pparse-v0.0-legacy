import io
import struct

import pytest
from fixtures_barracuda import model
from fixtures_batch import DATA
from format_checks import check_probe, check_truncation

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.barracuda import probe
from thirdparty.pparse.view.barracuda import Barracuda


def load(raw):
    return Barracuda(tolerant=False).from_bytesio(io.BytesIO(raw), "m.nn")


def test_probe_and_no_false_positives():
    real = (DATA / "barracuda" / "3DBall.nn").read_bytes()
    check_probe(probe, {"barracuda"}, [real, model(), model(19)], name="model.nn" if False else "file.bin")


@pytest.mark.parametrize("version,half", [(16, False), (18, False), (19, False), (20, False), (20, True)])
def test_versions(version, half):
    raw = model(version, half)
    view = load(raw)
    assert view.complete
    tensors = view.tensors()
    code, width = ("e", 2) if half else ("f", 4)
    assert [t["type"] for t in tensors] == ["F16" if half else "F32"] * 2
    for tensor, first, count in zip(tensors, (0, 6), (6, 3)):
        data = struct.pack(f"<{count}{code}", *range(first, first + count))
        assert raw[tensor["offset"] : tensor["offset"] + count * width] == data == tensor["data"].value
    graph = view.graph()
    assert graph["errors"] == [] and [n["op_type"] for n in graph["nodes"]] == ["Load", "Dense", "Activation"]
    assert graph["edges"] == [dict(producer=1, tensor="dense", consumer=2)]
    assert graph["nodes"][2]["attributes"]["activation"] == "Relu"
    assert [r["kind"] for r in view.regions()] == (["padding"] if version >= 19 else [])
    if version >= 18:
        assert view.metadata()["producer_name"] == "unit-test" and view.metadata()["metadata"] == {"author": "né 🙂"}
        if version >= 19:
            assert view.tensors()[0]["offset"] % 16 == 0


def test_public_ml_agents_sample():
    raw = (DATA / "barracuda" / "3DBall.nn").read_bytes()
    view = load(raw)
    value = view.root_node().value
    assert view.complete and view.regions() == []
    assert value["version"] == 16 and len(value["layers"]) == 34
    assert value["data_offset"] + value["data_length"] == len(raw)  # the weights end the file
    graph = view.graph()
    assert graph["errors"] == [] and graph["inputs"] == ["vector_observation"]
    spans = sorted((t["offset"], t["nbytes"]) for t in view.tensors())
    assert spans[0][0] == value["data_offset"]
    assert all(a + n == b for (a, n), (b, _) in zip(spans, spans[1:]))


def test_truncation():
    check_truncation(Barracuda, model(), "m.nn", cuts=10000)
    check_truncation(Barracuda, (DATA / "barracuda" / "3DBall.nn").read_bytes(), "m.nn")


@pytest.mark.parametrize("offset,value", [(8, -1), (8, 1 << 30), (12, -5), (12, 1 << 30), (0, 99)])
def test_hostile(offset, value):
    raw = bytearray(model())
    struct.pack_into("<i", raw, offset, value)
    with pytest.raises(pparse.UnsupportedFormatException):
        load(bytes(raw))


def test_tensor_beyond_the_file():
    raw = model(16).replace(struct.pack("<qii", 6, 4, 3), struct.pack("<qii", 1 << 40, 4, 3))
    view = Barracuda().from_bytesio(io.BytesIO(raw), "m.nn")
    assert any(isinstance(e, pparse.EndOfDataException) for e in view.errors)
