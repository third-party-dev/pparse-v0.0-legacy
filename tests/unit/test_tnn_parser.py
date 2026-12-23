"""TNN graphs and weights. See docs/formats/FORMAT-tnn.md."""

import io
import os
import struct
from pathlib import Path

import fixtures_tnn as fx
import pytest
from format_checks import check_probe, check_truncation, sample

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tnn import meta, probe
from thirdparty.pparse.lib import Rank
from thirdparty.pparse.view.tnn import Tnn

DATA = Path(__file__).resolve().parent.parent / "data" / "tnn"
PROTO, MODEL = fx.model(2)


def view(raw, companion=None, name="m"):
    return Tnn(companion=companion).from_bytesio(io.BytesIO(raw), name)


def table(found):
    return {t["name"]: (t["type"], t["shape"], found.tensor_values(t).tobytes()) for t in found.tensors()}


def test_probe():
    old = MODEL[4:]
    own = {"tnn-proto", "tnn-model"}
    positives = [PROTO, MODEL, old, *fx.model(1), (DATA / "packed.tnnproto").read_bytes(), (DATA / "packed.tnnmodel").read_bytes()]
    check_probe(probe, own, positives, "m.bin")
    assert all(probe(sample(raw, "m.bin")).rank == Rank.STRUCTURE for raw in positives)
    assert "version 2" in probe(sample(MODEL, "x")).reason and "version 1" in probe(sample(fx.model(1)[0], "x")).reason
    assert probe(sample(b'"1 5 1 ,"\n"data 1 3 8 8 ,"\n', "m.tnnproto")).rank == Rank.MAGIC
    assert probe(sample(b'"1 5 1 ,"\n"data 1 3 8 8 ,"\n', "m.csv")) is None
    assert probe(sample(b"junk" * 20, "m.tnnmodel")).rank == Rank.EXTENSION
    assert probe(sample(b"junk" * 20, "m")) is None


def test_graph():
    found = view(PROTO, MODEL)
    graph = found.graph()
    assert found.errors == [] and graph["errors"] == []
    assert (graph["inputs"], graph["outputs"], graph["shapes"]) == (["data"], ["b15"], {"data": [1, 3, 8, 8]})
    assert len(graph["nodes"]) == 16 and [(e["producer"], e["consumer"]) for e in graph["edges"]] == [(i, i + 1) for i in range(15)]
    conv = graph["nodes"][0]
    assert conv["op_type"] == "Convolution" and conv["initializers"] == ["l0.filter", "l0.bias"]
    assert (conv["attributes"]["output_channel"], conv["attributes"]["kernel_h"], conv["attributes"]["pad_type"]) == (4, 3, -1)
    assert graph["nodes"][15]["attributes"] == {"orders": [0, 2, 3, 1]}
    assert graph["nodes"][4]["attributes"] == {"num_output": 5, "has_bias": 1, "transpose": 0, "axis": 1}
    assert found.metadata()["quantized"] is True


def test_every_resource_layout():
    found = view(MODEL, PROTO)
    assert found.errors == [] and found.metadata()["unsupported"] is None
    tensors = table(found)
    assert tensors["l2.filter"][:2] == ("I8", [4, 3, 3, 3]) and tensors["l2.zero_point"][:2] == ("I8", [4])
    assert tensors["l2.scale"][:2] == ("F32", [4]) and tensors["l1.filter"][:2] == ("F16", [4, 3, 3, 3])
    assert "l1.bias" not in tensors and "l5.bias" not in tensors  # has_bias 0, and an empty buffer
    assert tensors["l9.weight"][:2] == ("I64", [2, 3]) and "l11.data" not in tensors
    assert tensors["l13.indices"][:2] == ("I32", [2, 1])
    assert tensors["c1"][:2] == ("F32", [2, 2])
    assert tensors["l0.filter"][2] == bytes(i * 7 % 251 for i in range(432))


def test_what_tnn_writes():
    """packed.* is the fixture after TNN's loader and packer: same graph, same tensors but for what TNN changes."""
    assert (DATA / "packed.tnnproto").read_bytes() == PROTO
    found = Tnn().open_fpath(str(DATA / "packed.tnnmodel"))
    assert found.errors == [] and found.graph()["errors"] == []
    mine, theirs = table(view(MODEL, PROTO)), table(found)
    # The packer writes only the scale of dynamic-range layers, and the loader replaces an empty bias with zeros.
    assert set(mine) - set(theirs) == {"l2.zero_point", "l4.zero_point"} and set(theirs) - set(mine) == {"l5.bias"}
    assert theirs["l5.bias"][2] == bytes(16)
    assert all(mine[name] == theirs[name] for name in set(mine) & set(theirs))


def test_version_1_shapes_come_from_the_graph():
    proto, model = fx.model(1)
    found = view(model, proto)
    records = {t["name"]: t for t in found.tensors()}
    assert (records["l0.filter"]["shape"], records["l0.filter"]["shape_source"]) == ([4, 3, 3, 3], "graph")
    assert records["l3.weight"]["shape"] == [5, 4] and records["l12.weight"]["shape"] == [16]
    alone = {t["name"]: t["shape"] for t in view(model).tensors()}
    assert alone["l0.filter"] == [108] and set(alone) == set(records)
    assert table(found)["l0.filter"][2] == table(view(MODEL))["l0.filter"][2]


def test_a_shape_that_does_not_fit_is_kept_aside():
    at = MODEL.index(struct.pack("<5i", 4, 4, 3, 3, 3))
    record = view(MODEL[: at + 4] + struct.pack("<i", 9) + MODEL[at + 8 :]).tensors()[0]
    assert record["shape"] == [108] and record["stored_shape"] == [9, 3, 3, 3]


def test_blob_scale():
    body = struct.pack("<Ii", fx.V2, 2)
    for name, dims in (("data_scale_data_", 3), ("nowhere_scale_data_", 1)):
        body += fx.resource(600, "BlobScale", name, fx.raw(2, [dims]) + fx.raw(0, [dims]) + fx.raw(3, [dims]))
    found = view(body, PROTO)
    assert [t["name"].rsplit(".")[-1] for t in found.tensors()[:3]] == ["zero_point", "scale", "bias"]
    assert [e for e in found.graph()["errors"] if "belong" in e] == ["weights of nowhere_scale_data_ belong to no layer"]


def test_model_without_magic():
    found = view(MODEL[4:])
    assert found._value()["version"] == 0 and len(found._value()["resources"]) == 14 and found.errors == []


@pytest.mark.parametrize("raw", [PROTO, MODEL, *fx.model(1), MODEL[4:]])
def test_every_byte_is_named(raw):
    regions = view(raw).regions()
    assert regions[0]["offset"] == 0 and regions[-1]["offset"] + regions[-1]["length"] == len(raw)
    assert all(a["offset"] + a["length"] == b["offset"] for a, b in zip(regions, regions[1:]))
    assert not [r for r in regions if r["kind"] == "opaque"]


def test_unknown_layer_keeps_the_rest_opaque():
    body = struct.pack("<Ii", fx.V2, 3)
    body += fx.resource(35, "PReLU", "a", fx.text("a") + fx.raw(0, [2])) + fx.resource(9999, "Mystery", "b", b"\1" * 40)
    found = view(body)
    assert [t["name"] for t in found.tensors()] == ["a.slope"] and "Mystery" in found.metadata()["unsupported"]
    region = found.regions()[-1]
    assert region["kind"] == "opaque" and region["length"] == len(fx.resource(9999, "Mystery", "b", b"\1" * 40))


def test_hostile():
    def errors(raw):
        return view(raw).errors

    assert isinstance(errors(struct.pack("<Ii", fx.V2, 20000))[0], pparse.UnsupportedFormatException)
    huge = struct.pack("<Ii", fx.V2, 1) + fx.resource(35, "PReLU", "a", fx.text("a") + struct.pack("<Iiii", fx.V2, 0, 1 << 30, 0))
    assert isinstance(errors(huge)[0], pparse.EndOfDataException)
    for bad in (struct.pack("<Iiii", fx.V2, 0, 4, 1 << 30), struct.pack("<Iiii", 7, 0, 4, 0), struct.pack("<Iiii", fx.V2, 99, 4, 0)):
        found = view(struct.pack("<Ii", fx.V2, 1) + fx.resource(35, "PReLU", "a", fx.text("a") + bad))
        assert found.errors == [] and found.metadata()["unsupported"] and found.regions()[-1]["kind"] == "opaque"
    many = b'"1 2 1 4206624772 ,"\n"data 1 3 0 ,"\n"data b ,"\n"b ,"\n"1 ,"\n"Add a 999999 1 data b ,"\n'
    assert isinstance(errors(many)[0], pparse.UnsupportedFormatException)


def test_graph_errors():
    broken = PROTO.replace(b" b3 b4 ", b" nope b4 ").replace(b'" 16 ,"', b'" 15 ,"')
    errors = view(broken).graph()["errors"]
    assert any("nope" in e for e in errors) and any("15 layers" in e for e in errors)


def test_attributes():
    assert meta.attributes("Reshape", ["0", "4", "4", "0", "0", "-1", "1"]) == dict(axis=0, num_axes=4, shape=[0, 0, -1, 1])
    assert meta.attributes("Reshape", ["0", "4", "-1", "1"]) == dict(axis=0, num_axes=4, reshape_type=1)
    assert meta.attributes("QuantizedPooling", ["1"]) == dict(pool_type=1)
    assert meta.attributes("ReduceMean", ["1", "2", "3"]) == dict(keep_dims=1, axis=[2, 3])
    assert meta.attributes("Permute", ["9", "1"]) == dict(extra=["9", "1"])
    assert meta.attributes("Mystery", ["9"]) == dict(extra=["9"])


@pytest.mark.parametrize("raw,name", [(PROTO, "m.tnnproto"), (MODEL, "m.tnnmodel"), (fx.model(1)[1], "m.tnnmodel")])
def test_truncated(raw, name):
    check_truncation(Tnn, raw, name)


@pytest.mark.skipif("PPARSE_TNN_SAMPLE" not in os.environ, reason="set PPARSE_TNN_SAMPLE to squeezenet_v1.1.tnnmodel")
def test_public_model():
    found = Tnn().open_fpath(os.environ["PPARSE_TNN_SAMPLE"])
    graph = found.graph()
    assert found.errors == [] and graph["errors"] == [] and (len(graph["nodes"]), len(graph["edges"])) == (65, 72)
    assert len(found.tensors()) == 52 and found.coverage()["fraction"] == 1.0
    assert found.tensors()[0]["shape"] == [64, 3, 3, 3]
