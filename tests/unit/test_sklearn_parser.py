import hashlib
import io
import json
import pickle
import random
from pathlib import Path

import pytest
from format_checks import check_truncation

from thirdparty.pparse.lazy.sklearn import probe
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.sklearn import Sklearn

LAB = Path(__file__).parents[1] / "data" / "sklearn"
ORACLE = json.loads((LAB / "oracle.json").read_text())["files"]


def load(raw, tolerant=False):
    return Sklearn(tolerant=tolerant).from_bytesio(io.BytesIO(raw), "m.pkl")


def sample(data):
    return ProbeInput("m.pkl", None, len(data), data, b"")


def test_probe():
    for name in ORACLE:
        assert probe(sample((LAB / name).read_bytes())).rank == Rank.STRUCTURE, name
    assert probe(sample(b"cscipy.sparse\ncsr_matrix\n)R.")) is not None
    others = (pickle.dumps({"a": [1, 2]}), pickle.dumps(io.BytesIO), b"cnolearn.lasagne.base\nNeuralNet\n", b"(sklearn.",
              b"sklearn", b"", b"\x80\x04\x95")
    for raw in others:
        assert probe(sample(raw)) is None, raw


@pytest.mark.parametrize("name", ORACLE)
def test_matches_scikit_learn(name):
    view = load((LAB / name).read_bytes())
    tensors = {tensor["name"]: tensor for tensor in view.tensors()}
    for key, (shape, digest) in ORACLE[name].items():
        assert tensors[key]["shape"] == shape
        assert hashlib.sha256(view.tensor_data(tensors[key])).hexdigest() == digest, key
    meta = view.metadata()
    assert meta["sklearn_version"] and meta["class_name"].startswith("sklearn.")
    graph = view.graph()
    if name.startswith("pipeline"):
        assert [n["name"] for n in graph["nodes"]] == ["Pipeline", "scale", "clf"]
        assert graph["edges"] == [dict(producer=1, tensor="", consumer=2)]
        assert graph["nodes"][2]["attributes"]["C"] == 0.5
    else:
        nodes = tensors["estimators_.0.tree_.nodes"]
        assert nodes["type"] is None and nodes["nbytes"] % nodes["shape"][0] == 0
        assert graph["edges"] == []


def test_nothing_is_executed():
    hostile = b"csklearn.x\nEstimator\n)\x81}q\x00X\x01\x00\x00\x00acos\nsystem\nX\x04\x00\x00\x00true\x85Rsb."
    view = load(hostile)
    assert view.metadata()["class_name"] == "sklearn.x.Estimator"
    assert view.estimators()[0]["attributes"]["a"] == "os.system"


@pytest.mark.parametrize("name", ORACLE)
def test_truncation_and_corruption(name):
    raw = (LAB / name).read_bytes()
    check_truncation(Sklearn, raw, "m.pkl", cuts=50)
    rng = random.Random(5)
    for _ in range(60):
        broken = bytearray(raw)
        broken[rng.randrange(len(broken))] = rng.randrange(256)
        view = load(bytes(broken), tolerant=True)
        try:
            view.graph(), view.tensors(), view.metadata()
        except Exception as error:
            assert view.errors, repr(error)
