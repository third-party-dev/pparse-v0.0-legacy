"""TensorFlow graphs, SavedModels and their variables, against what TensorFlow reads. See docs/formats/FORMAT-tf.md."""

import io
import json
import os
import shutil
import struct
from pathlib import Path

import fixtures_tf as fx
import pytest
from format_checks import check_probe, check_truncation, sample

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tf import probe
from thirdparty.pparse.lib import Rank
from thirdparty.pparse.view.tf import Tf, split_input

np = pytest.importorskip("numpy")
DATA = Path(__file__).resolve().parent.parent / "data" / "tf"
FILES = {
    "frozen.pb": "frozen", "frozen.pbtxt": "frozen", "saver/model.ckpt.meta": "saver", "saved": "saved", "saved/saved_model.pb": "saved",
}


def view(name):
    found = Tf(tolerant=False).open_fpath(str(DATA / name))
    assert found.errors == []
    return found


def memory(raw, name="graph.pb"):
    return Tf().from_bytesio(io.BytesIO(raw), name)


def oracle(name):
    return json.loads((DATA / f"{FILES[name]}.oracle.json").read_text())


def plain(array):
    if array.dtype == object:
        return [item.decode() for item in array.reshape(-1)]
    return [str(item) for item in array.astype("f8" if array.dtype.kind == "f" else array.dtype).reshape(-1)]


def rows(nodes):
    return [[node["name"], node["op_type"], [item["name"] for item in node["inputs"]]] for node in nodes]


def test_probe():
    own = {"tf-graph", "tf-text", "tf-saved", "tf-meta", "tf-memmapped", "protobuf-text"}  # the text fixture is a GraphDef
    raw = {name: (DATA / name).read_bytes() for name in ("frozen.pb", "frozen.pbtxt", "saver/model.ckpt.meta", "saved/saved_model.pb")}
    check_probe(probe, own, [*raw.values(), fx.memmapped()], "m.pb")
    labels = ["TensorFlow GraphDef", "TensorFlow GraphDef (text)", "TensorFlow MetaGraphDef", "TensorFlow SavedModel"]
    for data, label in zip(raw.values(), labels):
        assert (probe(sample(data, "x")).rank, probe(sample(data, "x")).label) == (Rank.STRUCTURE, label)
        cut = probe(pparse.ProbeInput("x", "x", len(data), data[:300]))  # a large message is judged by its first part
        assert cut is not None and cut.label == label
    assert probe(sample(fx.memmapped(), "x")).label == "TensorFlow memory-mapped GraphDef"
    assert probe(sample((DATA / "saved" / "fingerprint.pb").read_bytes(), "fingerprint.pb")).rank == Rank.STRUCTURE
    assert probe(sample(b"junk" * 9, "m.pbmm")).rank == Rank.EXTENSION


@pytest.mark.parametrize(
    "raw",
    [
        b"\x08\x07\x12\x07pytorch\x1a\x052.0.1:\x04\x0a\x02\x0a\x00",  # ONNX
        fx.field(1, fx.field(1, "a") + fx.field(2, "FlowLimiterCalculator") + fx.field(3, "in") + fx.field(4, "out")),  # MediaPipe
        fx.field(1, "predict") + fx.field(2, fx.field(1, "x") + fx.field(2, "y") + fx.field(4, "Relu")),  # Caffe2
        fx.field(1, fx.field(1, 0) + fx.field(2, 1)),  # Paddle
        b'node { name: "a" calculator: "B" input_stream: "c" }',
        b'"""docs"""\nx = \'node { name: "a" op: "B" }\'',
    ],
)
def test_other_messages_are_not_tensorflow(raw):
    assert probe(sample(raw, "m.pb")) is None


@pytest.mark.parametrize("name", FILES)
def test_nodes_and_functions(name):
    graph, expected = view(name).graph(), oracle(name)
    assert graph["errors"] == [] and rows(graph["nodes"]) == expected["nodes"]
    assert {key: rows(sub["nodes"]) for key, sub in graph["subgraphs"].items()} == expected["functions"]
    assert all(sub["errors"] == [] for sub in graph["subgraphs"].values())


@pytest.mark.parametrize("name", FILES)
def test_constants(name):
    found, expected = view(name), oracle(name)["constants"]
    records = {t["name"]: t for t in found.tensors() if t["kind"] == "constant"}
    assert set(records) == set(expected)
    for key, want in expected.items():
        assert records[key]["shape"] == want["shape"] and plain(found.tensor_values(records[key])) == want["values"]


def test_constant_data_is_in_the_file():
    found, raw = view("frozen.pb"), (DATA / "frozen.pb").read_bytes()
    record = next(t for t in found.tensors() if t["name"] == "weights")
    assert (record["type"], record["storage"], record["nbytes"]) == ("F32", "content", 48)
    data = np.frombuffer(raw, "<f4", 12, record["offset"])
    assert data.tolist() == [i / 8 for i in range(12)]
    assert {t["name"]: t["type"] for t in found.tensors()}["bf16"] == "BF16"
    assert [r["length"] for r in found.regions() if r["name"] == "weights"] == [48] and found.coverage()["fraction"] == 1.0


@pytest.mark.parametrize("name", ["saver/model.ckpt.meta", "saved"])
def test_variables(name):
    found, expected = view(name), oracle(name)["variables"]
    records = {t["name"]: t for t in found.variables() if t["type"] != "STRING"}
    assert {key: [float(x) for x in plain(found.tensor_values(r))] for key, r in records.items()} == {
        key: [float(x) for x in values] for key, values in expected.items()
    }
    assert all(r["data_file"].endswith(".data-00000-of-00001") for r in records.values())


def test_saved_model():
    found, expected = view("saved"), oracle("saved")
    signatures = found.signatures()
    assert {
        name: dict(
            method=item["method"], inputs={k: v["name"] for k, v in item["inputs"].items()},
            outputs={k: v["name"] for k, v in item["outputs"].items()},
        )
        for name, item in signatures.items()
    } == expected["signatures"]
    assert signatures["serving_default"]["inputs"]["x"]["shape"] == [-1, 2]
    info = found.metadata()
    assert info["graphs"][0]["tensorflow_version"] == expected["tensorflow_version"] and info["graphs"][0]["tags"] == ["serve"]
    root = found.checkpoint_objects()[0]
    assert {"w", "offsets"} <= set(root["children"])
    print_ = Tf().open_fpath(str(DATA / "saved" / "fingerprint.pb")).metadata()
    assert print_["saved_model_checksum"] == expected["fingerprint"]


def test_attributes_and_edges():
    graph = view("frozen.pb").graph()
    nodes = {node["name"]: node for node in graph["nodes"]}
    assert graph["inputs"] == ["x"] and "last" in graph["outputs"]
    assert nodes["x"]["attributes"] == {"dtype": "F32", "shape": [-1, 4]}
    assert nodes["parts"]["attributes"] == {"T": "F32", "num_split": 3}
    assert nodes["weights"]["attributes"]["value"] == {"tensor": "F32", "shape": [4, 3]}
    assert nodes["last"]["inputs"] == [dict(node="parts", output=None, port=2, control=False, name="parts:2")]
    kinds = {edge["kind"] for edge in graph["edges"] if edge["consumer"] == nodes["y"]["index"]}
    assert "data" in kinds and any(edge["kind"] == "control" for edge in graph["edges"])
    assert split_input("while:body:1") == dict(node="while", output="body", port=1, control=False)


def test_missing_variables(tmp_path):
    shutil.copy(DATA / "saved" / "saved_model.pb", tmp_path / "saved_model.pb")
    found = Tf().open_fpath(str(tmp_path))
    assert found.errors == [] and found.variables() == [] and len(found.graph()["nodes"]) == 12
    (tmp_path / "variables").mkdir()
    shutil.copy(DATA / "saved" / "variables" / "variables.index", tmp_path / "variables" / "variables.index")
    found = Tf().open_fpath(str(tmp_path))  # the index without its data: names, types and offsets still there
    record = next(t for t in found.variables() if t["key"].startswith("w/"))
    assert record["shape"] == [2, 3] and record["offset"] == 0
    with pytest.raises(pparse.EndOfDataException):
        found.tensor_values(record)


@pytest.mark.parametrize("lengths", [True, False])
def test_memmapped(lengths):
    raw = fx.memmapped(lengths)
    found = memory(raw, "m.pbmm")
    assert found.errors == [] and found.graph()["errors"] == [] and found.metadata()["encoding"] == "memmapped"
    (record,) = found.tensors()
    assert (record["name"], record["shape"], record["offset"]) == ("weights", [2, 2], 0)
    assert found.tensor_values(record).tolist() == [[1.5, -2.0], [0.25, 8.0]]
    assert sum(r["length"] for r in found.regions()) == len(raw)


def test_memmapped_hostile():
    raw = fx.memmapped()
    assert probe(sample(raw[:-8] + struct.pack("<Q", len(raw)), "m")) is None
    broken = raw.replace(b"memmapped_package://.", b"memmapped_package://!")
    assert isinstance(memory(broken, "m.pbmm").errors[0], pparse.UnsupportedFormatException)
    missing = memory(raw.replace(b"\x12\x1bmemmapped_package://weights\x18", b"\x12\x1bmemmapped_package://weightz\x18"), "m.pbmm")
    (record,) = missing.tensors()
    assert "missing" in record["error"]
    with pytest.raises(ValueError):
        missing.tensor_values(record)


def test_hostile_tensors():
    def const(tensor):
        return memory(fx.node("c", "Const", dtype=fx.field(6, 1), value=fx.field(8, tensor)))

    huge = const(fx.field(1, 1) + fx.field(2, fx.shape(1 << 40, 1 << 20)))
    with pytest.raises(ValueError):
        huge.tensor_values(huge.tensors()[0])
    short = const(fx.field(1, 1) + fx.field(2, fx.shape(4)) + fx.field(4, b"abc"))
    assert short.tensors()[0]["error"] == "3 bytes stored, 16 expected"
    many = const(fx.field(1, 3) + fx.field(2, fx.shape(1)) + fx.field(7, b"\1\2\3"))
    with pytest.raises(ValueError):
        many.tensor_values(many.tensors()[0])


def test_graph_errors():
    raw = fx.node("a", "Relu", ["gone", "^b"], T=fx.field(6, 1), f=fx.field(10, fx.field(1, "nowhere"))) + fx.node("a", "NoOp") + fx.node("b", "NoOp")
    errors = memory(raw).graph()["errors"]
    assert any("gone" in e for e in errors) and any("twice" in e for e in errors) and any("nowhere" in e for e in errors)


def test_unknown_fields_are_opaque():
    raw = fx.node("a", "NoOp", x=fx.field(3, 1)) + fx.field(4, fx.field(1, 9) + fx.field(77, b"later"))
    regions = memory(raw).regions()
    assert [(r["kind"], r["length"]) for r in regions] == [("structure", len(raw) - 5), ("opaque", 5)]


@pytest.mark.parametrize("name", ["frozen.pb", "frozen.pbtxt", "saver/model.ckpt.meta", "saved/saved_model.pb"])
def test_truncated(name):
    check_truncation(Tf, (DATA / name).read_bytes(), os.path.basename(name))


def test_truncated_memmapped():
    check_truncation(Tf, fx.memmapped(), "m.pbmm")
