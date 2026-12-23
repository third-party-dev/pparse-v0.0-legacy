import io
import json
import struct

import pytest
from fixtures_batch import DATA
from format_checks import check_probe, check_truncation

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.catboost import probe
from thirdparty.pparse.view.catboost import CatBoost

LAB = DATA / "catboost"
NAMES = ("regression", "multiclass", "categorical", "lossguide")


def load(raw):
    return CatBoost(tolerant=False).from_bytesio(io.BytesIO(raw), "m.cbm")


def test_probe_and_no_false_positives():
    check_probe(probe, {"catboost"}, [(LAB / f"{n}.cbm").read_bytes() for n in NAMES])


@pytest.mark.parametrize("name", NAMES)
def test_against_the_framework(name):
    raw = (LAB / f"{name}.cbm").read_bytes()
    oracle = json.loads((LAB / f"{name}.oracle.json").read_text())
    view = load(raw)
    assert view.complete and view.regions() == []
    graph = view.graph()
    assert graph["errors"] == []
    assert len(graph["nodes"]) == oracle["tree_count"]
    assert graph["attributes"]["scale"] == pytest.approx(oracle["scale"])
    bias = graph["attributes"]["multi_bias"] or [graph["attributes"]["bias"]]
    assert bias == pytest.approx(oracle["bias"])
    for tensor in view.tensors():
        code = {"F64": "d", "F32": "f", "I32": "i", "U32": "I"}[tensor["type"]]
        packed = raw[tensor["offset"] : tensor["offset"] + tensor["nbytes"]]
        assert list(struct.unpack(f"<{tensor['shape'][0]}{code}", packed)) == tensor["values"], tensor["name"]

    for node, tree in zip(graph["nodes"], oracle["oblivious_trees"] or []):
        attributes = node["attributes"]
        assert attributes["split_ids"] == [s["split_index"] for s in tree["splits"]]
        for found, want in zip(attributes["splits"], tree["splits"]):
            if want["split_type"] == "FloatFeature":
                assert (found["type"], found["index"]) == ("float", want["float_feature_index"])
                assert found["border"] == pytest.approx(want["border"])
        flat = [v for leaf in attributes["leaf_values"] for v in (leaf if isinstance(leaf, list) else [leaf])]
        assert flat == pytest.approx(tree["leaf_values"])


def _paths(tree, path=()):
    if "value" in tree:
        yield path, tree["value"]
        return
    split = tree["split"]["split_index"]
    yield from _paths(tree["left"], path + ((split, False),))
    yield from _paths(tree["right"], path + ((split, True),))


def test_non_symmetric_trees_match_the_framework():
    view = load((LAB / "lossguide.cbm").read_bytes())
    oracle = json.loads((LAB / "lossguide.oracle.json").read_text())
    bins = view.bin_features()
    for node, tree in zip(view.graph()["nodes"], oracle["trees"]):
        sub = node["subgraph"]
        by_index = {n["index"]: n for n in sub["nodes"]}

        def walk(index, path=()):
            current = by_index[index]
            if current["op_type"] == "Leaf":
                yield path, current["attributes"]["value"]
                return
            key = next(i for i, b in enumerate(bins) if b["feature"] == current["inputs"][0] and b.get("border") == current["attributes"]["border"])
            for edge in sub["edges"]:
                if edge["producer"] == index:
                    yield from walk(edge["consumer"], path + ((key, bool(edge["branch"])),))

        found, want = sorted(walk(0)), sorted(_paths(tree))
        assert [p for p, _ in found] == [p for p, _ in want]
        assert [v for _, v in found] == pytest.approx([v for _, v in want])


def test_ctr_tables_and_provenance():
    view = load((LAB / "categorical.cbm").read_bytes())
    assert view.metadata()["part_ids"] == ["static_provider_v1"]
    assert len(view.root_node().value["ctr_tables"]) == 1
    assert view.metadata()["format_version"] == "FlabuffersModel_v1"
    assert "params" in view.metadata()["info"]


def test_truncation():
    check_truncation(CatBoost, (LAB / "categorical.cbm").read_bytes(), "m.cbm")


@pytest.mark.parametrize("patch", [(4, 0), (4, 0xFFFFFFF0), (8, 0xFFFFFFF0), (8, 0)])
def test_hostile(patch):
    raw = bytearray((LAB / "regression.cbm").read_bytes())
    struct.pack_into("<I", raw, *patch)
    view = CatBoost().from_bytesio(io.BytesIO(bytes(raw)), "m.cbm")
    assert view.errors
    assert all(isinstance(e, (pparse.EndOfDataException, pparse.UnsupportedFormatException)) for e in view.errors)


def test_unknown_trailing_part_is_opaque():
    raw = (LAB / "regression.cbm").read_bytes() + b"extra"
    view = load(raw)
    assert [(r["offset"], r["length"]) for r in view.regions()] == [(len(raw) - 5, 5)]
