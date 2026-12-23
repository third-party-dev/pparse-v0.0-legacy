"""XGBoost models in every encoding, checked against XGBoost's own answers. See docs/formats/FORMAT-xgboost.md."""

import io
import json
import math
import struct
from pathlib import Path

import pytest
from format_checks import check_probe, check_truncation, sample

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.xgboost import probe
from thirdparty.pparse.lib import Rank
from thirdparty.pparse.view.xgboost import Xgboost

DATA = Path(__file__).resolve().parent.parent / "data" / "xgboost"
FILES = sorted(p.name for p in DATA.iterdir() if p.name != "SOURCE.txt" and p.suffix in (".ubj", ".model", ".txt") or (p.suffix == ".json" and "oracle" not in p.name))
FORESTS = [name for name in FILES if not name.startswith("gblinear")]


def read(name):
    return (DATA / name).read_bytes()


def view(name):
    found = Xgboost().from_bytesio(io.BytesIO(read(name)), name)
    assert found.errors == []
    return found


def oracle(name):
    return json.loads((DATA / (name.split(".")[0] + ".oracle.json")).read_text())


def walk(found, nodes, row):
    """The leaf a row ends in, by the rules documented on ``Xgboost.trees``."""
    names, number = found.feature_names(), 0
    while "leaf" not in nodes[number]:
        node = nodes[number]
        feature = node["feature"]
        value = row[feature if isinstance(feature, int) else names.index(feature)]
        if value is None:
            left = node["default_left"]
        else:
            left = int(value) not in node["categories"] if "categories" in node else value < node["threshold"]
        number = node["left"] if left else node["right"]
    return number


def test_probe():
    own = {"xgboost-json", "xgboost-ubj", "xgboost-binary", "xgboost-text"}
    check_probe(probe, own, [read(name) for name in FILES])
    assert all(probe(sample(read(name))).rank == Rank.STRUCTURE for name in FILES)
    binary = read("gbtree.model")
    assert probe(sample(binary[4:])).rank == Rank.STRUCTURE  # files of old releases have no magic
    assert probe(sample(b"binf" + bytes(300))).rank == Rank.MAGIC
    assert probe(sample(b"bs64\tAAAA")).label == "XGBoost model (base64)"
    assert probe(sample(b'{"learner": {"a": 1}}')) is None
    assert probe(sample(bytes(300))) is None


@pytest.mark.parametrize("name", FORESTS)
def test_every_row_reaches_the_leaf_xgboost_reports(name):
    found, expected = view(name), oracle(name)
    trees = [nodes for _group, nodes in found.trees()]
    assert [[walk(found, nodes, row) for nodes in trees] for row in expected["rows"]] == expected["leaf"]


@pytest.mark.parametrize("name", [n for n in FORESTS if not n.startswith(("multiclass", "vector")) and not n.endswith(".txt")])
def test_leaf_values_add_up_to_the_margin(name):
    found, expected = view(name), oracle(name)
    trees, weights = [nodes for _group, nodes in found.trees()], found.tree_weights()
    score = float(str(found.metadata()["param"]["base_score"]).strip("[]"))
    base = score if name.startswith("categorical") else math.log(score / (1 - score))
    for row, margin in zip(expected["rows"], expected["margin"]):
        total = sum(nodes[walk(found, nodes, row)]["leaf"] * (weights[i] if weights else 1) for i, nodes in enumerate(trees))
        assert total + base == pytest.approx(margin, abs=1e-5)


def test_vector_leaves():
    found, expected = view("vector_leaf.ubj"), oracle("vector_leaf.ubj")
    base = json.loads(found.metadata()["param"]["base_score"])
    base = base if isinstance(base, list) else [base] * len(expected["margin"][0])  # 2.x stores one number for all
    trees = [nodes for _group, nodes in found.trees()]
    for row, margin in zip(expected["rows"], expected["margin"]):
        leaves = [nodes[walk(found, nodes, row)]["leaf"] for nodes in trees]
        assert [sum(column) + b for column, b in zip(zip(*leaves), base)] == pytest.approx(margin, abs=1e-5)


@pytest.mark.parametrize("name", [n for n in FILES if n.startswith("gblinear")])
def test_gblinear(name):
    found, expected = view(name), oracle(name)
    (tensor,) = found.tensors()
    weights = found.tensor_values(tensor)
    graph = found.graph()
    assert graph["errors"] == [] and graph["nodes"][0]["op_type"] == "Linear"
    for row, margin in zip(expected["rows"], expected["margin"]):
        assert sum(w * x for w, x in zip(weights, row) if x is not None) + weights[-1] == pytest.approx(margin, abs=1e-5)


@pytest.mark.parametrize("name", FORESTS)
def test_graph(name):
    graph = view(name).graph()
    assert graph["errors"] == [] and all(n["attributes"]["unreachable_nodes"] == 0 for n in graph["nodes"])
    assert len(graph["nodes"]) == len(oracle(name)["leaf"][0])


def test_dump_agrees_with_the_model():
    """Thresholds, gain and cover of the text dump and the binary model, against XGBoost's JSON dump."""
    def flat(tree):
        out, work = {}, [tree]
        while work:
            node = work.pop()
            out[node["nodeid"]] = node
            work += node.get("children", [])
        return out

    trees = [flat(tree) for tree in oracle("gbtree.txt")["trees"]]
    for name in ("gbtree.txt", "gbtree.model", "gbtree.ubj", "gbtree.json"):
        for expected, (_group, nodes) in zip(trees, view(name).trees()):
            assert set(nodes) == set(expected)
            for number, node in nodes.items():
                want = expected[number]
                assert node["cover"] == pytest.approx(want["cover"], rel=1e-6)
                if "leaf" in node:
                    assert node["leaf"] == pytest.approx(want["leaf"], rel=1e-6)
                else:
                    assert (node["left"], node["right"]) == (want["yes"], want["no"])
                    assert node["threshold"] == pytest.approx(want["split_condition"], rel=1e-6)
                    assert node["gain"] == pytest.approx(want["gain"], rel=1e-6)


def test_same_arrays_in_every_encoding():
    values = {}
    for name in ("gbtree.ubj", "gbtree.json", "gbtree.model"):
        found = view(name)
        values[name] = {t["name"].split("trees.")[-1]: found.tensor_values(t) for t in found.tensors()}
    for key, stored in values["gbtree.model"].items():
        if key.endswith(("base_weights", "sum_hessian", "split_conditions", "left_children", "right_children", "loss_changes")):
            assert values["gbtree.ubj"][key] == stored
            assert values["gbtree.json"][key] == pytest.approx(stored, rel=1e-6)


def test_nan_in_json():
    """XGBoost 2.0 writes NaN as the threshold of a category split. Plain JSON stays strict."""
    from thirdparty.pparse.view.json import Json

    data = read("categorical.json")
    at = data.index(b'"split_conditions":[') + len(b'"split_conditions":[')
    for word, check in ((b"NaN", math.isnan), (b"-Infinity", lambda x: x == -math.inf), (b"Infinity", lambda x: x == math.inf)):
        changed = data[:at] + word + data[data.index(b",", at) :]
        found = Xgboost().from_bytesio(io.BytesIO(changed), "m.json")
        assert found.errors == [] and found.graph()["errors"] == []
        assert check(next(t for t in found.tensors() if t["name"].endswith("0.split_conditions"))["values"][0])
        assert Json().from_bytesio(io.BytesIO(changed), "m.json").errors


def test_provenance():
    info = view("gbtree.ubj").metadata()
    assert (info["version"], info["booster"], info["objective"]["name"]) == ([1, 7, 6], "gbtree", "binary:logistic")
    assert view("gbtree.ubj").feature_names() == ["alpha", "beta", "gamma", "delta"]
    old = view("gbtree.model").metadata()
    assert (old["version"], old["param"]["num_feature"]) == ([1, 7], 4) and "objective" in old["attributes"]


def test_memory_snapshot_is_unwrapped():
    """Pickles hold {Config, Model}."""
    model = read("gbtree.ubj")

    def key(text):
        return b"L" + struct.pack(">q", len(text)) + text

    data = b"{" + key(b"Config") + b"{" + key(b"learner") + b"{}" + b"}" + key(b"Model") + model + b"}"
    assert probe(sample(data)).rank == Rank.STRUCTURE
    found = Xgboost().from_bytesio(io.BytesIO(data), "x")
    assert found.errors == [] and len(found.graph()["nodes"]) == 2


@pytest.mark.parametrize("name", FILES)
def test_every_byte_is_named(name):
    regions, size = view(name).regions(), len(read(name))
    assert regions[0]["offset"] == 0 and regions[-1]["offset"] + regions[-1]["length"] == size
    assert all(a["offset"] + a["length"] == b["offset"] for a, b in zip(regions, regions[1:]))
    assert not [r for r in regions if r["kind"] == "opaque"]


def test_trailing_bytes_are_reported():
    found = Xgboost().from_bytesio(io.BytesIO(read("gbtree.model") + b"extra"), "m")
    assert found.regions()[-1]["kind"] == "opaque" and found.regions()[-1]["length"] == 5


def test_hostile_binary():
    data = bytearray(read("gbtree.model"))
    header = 4 + 136 + 8 + len("binary:logistic") + 8 + len("gbtree")
    struct.pack_into("<i", data, header + 160 + 4, 1 << 30)  # nodes of tree 0
    found = Xgboost().from_bytesio(io.BytesIO(bytes(data)), "m")
    assert isinstance(found.errors[0], pparse.EndOfDataException) and found.root_node().value["trees"] == []
    data = bytearray(read("gbtree.model"))
    struct.pack_into("<i", data, header + 160 + 148 + 4, 0)  # the root is its own left child
    assert any("invalid left child" in error for error in Xgboost().from_bytesio(io.BytesIO(bytes(data)), "m").graph()["errors"])
    struct.pack_into("<I", data, header + 160 + 148 + 12, 77)
    assert any("feature index 77" in error for error in Xgboost().from_bytesio(io.BytesIO(bytes(data)), "m").graph()["errors"])


def test_hostile_document():
    document = json.loads(read("gbtree.json"))
    trees = document["learner"]["gradient_booster"]["model"]["trees"]
    trees[0]["left_children"][0] = 10**9
    trees[1]["split_conditions"].pop()
    errors = Xgboost().from_bytesio(io.BytesIO(json.dumps(document, separators=(",", ":")).encode()), "m.json").graph()["errors"]
    assert any("invalid left child" in e for e in errors) and any("differ in length" in e for e in errors)


@pytest.mark.parametrize("name", ["gbtree.model", "gbtree.ubj", "dart.model", "gblinear.model", "gbtree.txt"])
def test_truncated(name):
    check_truncation(Xgboost, read(name), name)
