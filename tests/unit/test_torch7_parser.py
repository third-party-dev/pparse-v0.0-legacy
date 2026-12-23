import importlib.util
import io
import struct
from pathlib import Path

import pytest
from fixtures_batch import DATA
from format_checks import check_probe, check_truncation, sample

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.torch7 import probe
from thirdparty.pparse.lib.identify import Rank
from thirdparty.pparse.view import torch7 as view_module
from thirdparty.pparse.view.torch7 import Torch7

_LAB = Path(__file__).resolve().parent.parent / "labs" / "torch7" / "make_samples.py"
_spec = importlib.util.spec_from_file_location("torch7_make_samples", _LAB)
make = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make)

BINARY, ASCII, GMODULE = ((DATA / "torch7" / name).read_bytes() for name in ("tiny.t7", "tiny_ascii.t7", "gmodule.t7"))
ENCODINGS = {
    "binary": {},
    "ascii": dict(ascii=True),
    "b32": dict(long_size=4),
    "big-endian": dict(order=">"),
    "big-endian-b32": dict(order=">", long_size=4),
}


def load(raw, **options):
    return Torch7(tolerant=False, **options).from_bytesio(io.BytesIO(raw), "m.t7")


def test_samples_match_their_generator():
    assert make.dump(make.model()) == BINARY and make.dump(make.model(), ascii=True) == ASCII
    assert make.dump(make.gmodel()) == GMODULE


def test_probe():
    own = {"torch7", "torch7-ascii", "torch7-gmodule"}
    check_probe(probe, own, [make.dump(make.model(), **options) for options in ENCODINGS.values()])
    for name, options in ENCODINGS.items():
        assert probe(sample(make.dump(make.model(), **options), "x")).rank == Rank.STRUCTURE, name
    old = make.dump(make.Obj("nn.Linear", {}, version=0))
    assert "nn.Linear" in probe(sample(old, "x")).reason
    for options in ENCODINGS.values():
        for table in ({"epoch": 1}, [1, 2]):
            raw = make.dump(table, **options)
            assert probe(sample(raw, "x.t7")).rank == Rank.STRUCTURE and probe(sample(raw, "x.bin")).rank == Rank.MAGIC
    assert probe(sample(b"hello world, hello", "x.t7")).rank == Rank.EXTENSION
    for raw in (b"PK\3\4" + bytes(40), b"4\n1\n3\nV 1\n5\nhello\n", b"3\n1\n2\n", b"4\n1\n999\nV 1\n", struct.pack("<4i", 4, 1, 3, 9)):
        assert probe(sample(raw, "x.net")) is None


@pytest.mark.parametrize("name", ENCODINGS)
def test_every_encoding_gives_the_same_model(name):
    numpy = pytest.importorskip("numpy")
    options = ENCODINGS[name]
    raw = make.dump(make.model(), **options)
    view = load(raw)
    root = view.root_node().value
    assert view.complete and view.regions() == []
    assert root["encoding"] == ("ascii" if name == "ascii" else "binary")
    assert root["long_size"] == (None if name == "ascii" else options.get("long_size", 8))

    extra = view.fields(view.fields(root["value"])["extra"])
    assert [extra[k] for k in (1, 2, "", "pi", "no", "big")] == ["text \u00e9", b"\xff\x00raw", "", 3.25, False, 1e300]
    assert view.entry(extra["vec"])["items"] == ["a", 2] and view.entry(extra["hash"])["items"] == [["k", True]]
    assert view.entry(extra["old"])["version"] == 0 and view.fields(extra["old"]) == {"a": 1}
    assert extra["root"] == root["value"]  # a reference, not a copy
    call = view.entry(extra["call"])
    assert not call["data"].is_loaded() and call["data"].value == b"\x1bLJ\x02\n not real bytecode"
    assert raw[call["data_offset"] :][: call["size"]] == call["data"].value
    assert view.fields(view.sequence(call["upvalues"])[0]) == {"name": "x", "id": 1, "value": 5}

    tensors = {t["name"]: t for t in view.tensors()}
    expected = {
        "modules.1.weight": ("F32", [[0, 0.5, 1], [1.5, 2, 2.5]]),
        "modules.1.bias": ("F32", [3, 3.5]),
        "modules.4.weight": ("F32", [[4, 5, 6], [4.5, 5.5, 6.5]]),  # strides 1, 2: stored transposed
        "modules.1.output": ("F32", []),
        "extra.byte": ("U8", [0, 10, 200, 255]),
        "extra.half": ("F16", [0, 0.5, 1]),
        "extra.ints": ("I32", [-7, 7]),
        "extra.cuda": ("F32", [1.5, -2.5]),
        "extra.double": ("F64", [[0.1], [float("inf")]]),
    }
    for path, (dtype, values) in expected.items():
        record = tensors[path]
        assert record["type"] == dtype
        assert numpy.array_equal(view.values(record), numpy.array(values, view.values(record).dtype)), path
        if record["offset"] is not None:
            order = ">" if "big" in name else "<"
            flat = numpy.frombuffer(raw, view.values(record).dtype.newbyteorder(order), len(view.values(record).ravel()), record["offset"])
            assert numpy.array_equal(flat, view.values(record).ravel())
    assert tensors["modules.1.weight"]["storage"] == tensors["modules.4.weight"]["storage"]
    assert tensors["modules.1.gradWeight"]["scratch"] and not tensors["modules.1.weight"]["scratch"]
    assert not tensors["modules.4.weight"]["contiguous"] and tensors["modules.4.weight"]["offset"] is None
    if name != "ascii":
        assert tensors["modules.1.bias"]["offset"] == tensors["modules.1.weight"]["offset"] + 24


def test_graph_follows_the_containers():
    graph = load(BINARY).graph()
    assert graph["errors"] == [] and graph["inputs"] == ["input"] and graph["outputs"] == ["modules.5.output"]
    assert [n["op_type"] for n in graph["nodes"]] == ["nn.Linear", "nn.Tanh", "cudnn.ReLU", "nn.CAddTable", "nn.Linear", "nn.View"]
    assert [(e["producer"], e["consumer"]) for e in graph["edges"]] == [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5)]
    assert graph["nodes"][0]["initializers"] == ["modules.1.weight", "modules.1.bias"]
    assert graph["nodes"][2]["attributes"] == {"inplace": True}
    assert graph["nodes"][5]["attributes"] == {"size": [-1, 6], "numElements": 6}


def test_nngraph():
    graph = load(GMODULE).graph()
    assert graph["errors"] == [] and graph["inputs"] == ["input.1", "input.2"] and graph["outputs"] == ["modules.3.output"]
    nodes = {n["name"]: n for n in graph["nodes"]}
    assert nodes["modules.1"]["inputs"] == ["input.1"] and nodes["modules.2"]["inputs"] == ["input.2"]
    assert nodes["modules.3"]["inputs"] == ["modules.1.output", "modules.2.output"]  # mapindex, not execution order


def test_containers():
    leaf = lambda name="nn.Tanh": make.Obj(name, {})  # noqa: E731
    concat = make.Obj("nn.Concat", {"dimension": 2, "modules": [leaf(), leaf()]})
    graph = load(make.dump(concat)).graph()
    assert [n["name"] for n in graph["nodes"]] == ["modules.1", "modules.2", ""] and graph["outputs"] == ["output"]
    assert graph["nodes"][2]["inputs"] == ["modules.1.output", "modules.2.output"]
    parallel = make.Obj("nn.Sequential", {"modules": [
        make.Obj("nn.ConcatTable", {"modules": [leaf("a.A"), leaf("a.B")]}), make.Obj("nn.ParallelTable", {"modules": [leaf("a.C"), leaf("a.D")]})]})  # fmt: skip
    graph = load(make.dump(parallel)).graph()
    assert [(e["producer"], e["consumer"]) for e in graph["edges"]] == [(0, 2), (1, 3)] and len(graph["outputs"]) == 2
    graph = load(make.dump(make.Obj("my.Container", {"modules": [leaf()]}))).graph()
    assert len(graph["nodes"]) == 2 and graph["edges"] == [] and "my.Container" in graph["errors"][0]
    shared = leaf()
    graph = load(make.dump({"net": make.Obj("nn.Sequential", {"modules": [shared, shared]})})).graph()
    assert graph["inputs"] == ["net.input"] and [n["name"] for n in graph["nodes"]] == ["net.modules.1", "net.modules.2"]
    assert graph["nodes"][0]["module"] == graph["nodes"][1]["module"]


def test_shared_modules_cannot_blow_up_the_graph(monkeypatch):
    monkeypatch.setattr(view_module, "MAX_NODES", 2000)
    module = make.Obj("nn.Tanh", {})
    for _ in range(60):  # 2 ** 60 paths
        module = make.Obj("nn.ConcatTable", {"modules": [module, module]})
    graph = load(make.dump(module)).graph()
    assert len(graph["nodes"]) <= 2001 and "too large" in graph["errors"][-1]
    loop = make.Obj("nn.Sequential", {})
    loop.fields["modules"] = [loop]
    graph = load(make.dump(loop)).graph()
    assert graph["nodes"] == [] and "too large" in graph["errors"][-1]


def test_deep_nesting_needs_no_recursion():
    raw = b"".join(struct.pack("<4id", 3, i, 1, 1, 1.0) for i in range(1, 20001)) + bytes(4)
    view = load(raw)
    assert view.complete and len(view.objects()) == 20000 and sum(1 for _ in view.walk()) == 20000


def test_long_width():
    bare = make.dump([make.storage("Float", make.ramp(5, 1))], long_size=4)
    assert load(bare).root_node().value["long_size"] == 4  # read as 8 bytes the size would not fit
    # a first element of zero reads like the upper half of an 8-byte size in a cut file: only the option can tell
    zero = make.dump([make.storage("Float", make.ramp(5))], long_size=4)
    assert not load(zero).complete and load(zero, long_size=4).complete
    unknown = make.dump(make.tensor("Float", []), long_size=8)
    assert load(unknown).root_node().value["long_size"] is None
    assert load(make.dump(make.tensor("Float", []), long_size=4), long_size=4).complete


def test_trailing_bytes_and_bad_tensors():
    view = load(BINARY + b"more")
    assert [(r["kind"], r["offset"], r["length"]) for r in view.regions()] == [("opaque", len(BINARY), 4)]
    store = make.storage("Float", make.ramp(4))
    tensors = load(make.dump([
        make.tensor("Float", [5], store), make.tensor("Float", [2], store, offset=3), make.tensor("Float", [2], store, strides=[-1]),
        make.tensor("Float", [2], None), make.tensor("Float", [1 << 40, 1 << 40], store, strides=[0, 0])])).tensors()  # fmt: skip
    assert ["error" in t for t in tensors] == [True, True, True, True, False]
    with pytest.raises(ValueError):
        load(BINARY).values(tensors[0])


@pytest.mark.parametrize(
    "raw",
    [
        b"9\n1\n",
        b"\x09\0\0\0\x01\0\0\0",
        b"4\n1\n3\nV 1\n4\nn n!\n",
        b"4\n1\n3\nV x\n4\nnn.A\n",
        b"4\n1\n4\nV 1\n4\nnn.A\n",
        b"4\n1\n0\n\n",
        b"4\n1\n-1\n",
        b"2\n-5\n",
        b"3\n1\n-1\n",
        b"1\nabc\n",
        b"1\n" + b"1" * 5000 + b"\n",
        struct.pack("<2ii3si17si", 4, 1, 3, b"V 1", 17, b"torch.FloatTensor", 100000),
        struct.pack("<2ii3si17si", 4, 1, 3, b"V 1", 17, b"torch.FloatTensor", -1),
        struct.pack("<2ii3si18sq", 4, 1, 3, b"V 1", 18, b"torch.FloatStorage", -1) + bytes(8),
        b"4\n1\n3\nV 1\n17\ntorch.FloatTensor\n2\n1 2 3\n",
    ],
)
def test_malformed(raw):
    with pytest.raises(pparse.UnsupportedFormatException):
        load(raw)


def test_huge_sizes_stop_quickly():
    storage = struct.pack("<2ii3si18sq", 4, 1, 3, b"V 1", 18, b"torch.FloatStorage", 1 << 40)
    for raw in (storage + bytes(100), struct.pack("<3i", 3, 1, 0x7FFFFFFF), struct.pack("<2i", 2, 0x7FFFFFFF),
                b"4\n1\n3\nV 1\n18\ntorch.FloatStorage\n999999999999\n1 2 3\n"):  # fmt: skip
        view = load(raw)  # a view records missing data, it never raises it
        assert not view.complete and [type(error) for error in view.errors] == [pparse.EndOfDataException]


def test_truncation():
    for raw in (BINARY, ASCII, GMODULE):
        check_truncation(Torch7, raw, "m.t7", cuts=10000)
