import io
import json
import math

import pytest
from fixtures_batch import DATA
from format_checks import check_probe, check_truncation

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.lightgbm import probe
from thirdparty.pparse.view.lightgbm import LightGbm

LAB = DATA / "lightgbm"
NAMES = ("regression", "multiclass", "categorical", "linear")


def load(raw, name="model.txt"):
    return LightGbm(tolerant=False).from_bytesio(io.BytesIO(raw), name)


def test_probe_and_no_false_positives():
    check_probe(probe, {"lightgbm"}, [(LAB / f"{n}.txt").read_bytes() for n in NAMES])


@pytest.mark.parametrize("name", NAMES)
def test_trees_match_the_framework(name):
    view = load((LAB / f"{name}.txt").read_bytes())
    oracle = json.loads((LAB / f"{name}.oracle.json").read_text())
    assert view.complete
    graph = view.graph()
    assert graph["errors"] == []
    assert graph["inputs"] == oracle["feature_names"]
    assert len(graph["nodes"]) == len(oracle["trees"])
    for node, tree in zip(graph["nodes"], oracle["trees"]):
        splits = [n for n in node["subgraph"]["nodes"] if n["op_type"] == "Split"]
        assert node["attributes"]["leaves"] == tree["num_leaves"] == tree["leaves"]
        for found, want in zip(splits, tree["splits"]):
            assert found["inputs"] == [oracle["feature_names"][want["feature"]]]
            attributes = found["attributes"]
            assert attributes["decision"] == want["decision"]
            assert attributes["default_left"] == want["default_left"]
            assert attributes["missing"] == want["missing"]
            if want["decision"] == "<=":
                assert math.isclose(attributes["threshold"], want["threshold"], rel_tol=1e-12)
            else:
                assert attributes["categories"] == [int(x) for x in want["threshold"].split("||")]
    assert {t["type"] for t in view.tensors()} <= {"F64", "I32", "I8"}
    assert view.metadata()["parameters"]["boosting"] == "gbdt"


def test_truncation():
    check_truncation(LightGbm, (LAB / "categorical.txt").read_bytes(), "model.txt")


@pytest.mark.parametrize(
    "old,new",
    [
        (b"tree_sizes=548 585", b"tree_sizes=99999999999 1"),
        (b"tree_sizes=548 585", b"tree_sizes=-5"),
        (b"tree_sizes=548 585", b"tree_sizes=10 585"),
        (b"Tree=0", b"Xree=0"),
        (b"num_leaves=4", b"num_leaves=x"),
        (b"end of trees", b"end of treez"),
    ],
)
def test_hostile(old, new):
    raw = (LAB / "categorical.txt").read_bytes().replace(old, new, 1)
    with pytest.raises(pparse.UnsupportedFormatException):
        load(raw)


def test_graph_reports_bad_indices():
    raw = (LAB / "categorical.txt").read_bytes().replace(b"left_child=-1 -2 -3", b"left_child=-1 -2 -9", 1)
    assert load(raw).graph()["errors"]
