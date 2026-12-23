import io
import os
import struct

import pytest
from fixtures_batch import DATA
from format_checks import check_probe, check_truncation

from thirdparty.pparse.lazy.lasagne import probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.view.lasagne import Lasagne

LAB = DATA / "lasagne"
FILES = ("net-p2.pkl", "net-p4.pkl", "net.joblib")
NAMES = {"lasagne-p2", "lasagne-p4", "lasagne-joblib"}


def test_probe_and_no_false_positives():
    check_probe(probe, NAMES, [(LAB / name).read_bytes() for name in FILES], name="model.pkl")


@pytest.mark.parametrize("name", FILES)
def test_layers_and_parameters(name):
    raw = (LAB / name).read_bytes()
    view = Lasagne(tolerant=False).from_bytesio(io.BytesIO(raw), name)
    weights, bias = view.tensors()
    assert (weights["name"], weights["type"], weights["shape"]) == ("output.W", "F32", [3, 2])
    assert weights["tags"] == ["regularizable", "trainable"]
    assert view.tensor_data(weights) == struct.pack("<6f", *range(6))
    assert (bias["name"], view.tensor_data(bias)) == ("output.b", struct.pack("<2d", 0.5, -0.5))
    if weights["offset"] is not None:
        assert raw[weights["offset"] : weights["offset"] + weights["nbytes"]] == view.tensor_data(weights)
    graph = view.graph()
    assert graph["errors"] == [] and graph["inputs"] == ["input"] and graph["outputs"] == ["output"]
    assert graph["edges"] == [dict(producer=0, tensor="input", consumer=1)]
    assert graph["nodes"][1]["op_type"] == "lasagne.layers.dense.DenseLayer"
    assert graph["nodes"][1]["attributes"] == dict(input_shape=[None, 3], num_units=2)
    assert view.metadata()["max_epochs"] == 1 and view.metadata()["epochs_recorded"] == 1


@pytest.mark.parametrize("name", FILES[:2])
def test_truncation(name):
    check_truncation(Lasagne, (LAB / name).read_bytes(), name)


def test_another_pickle_has_no_network():
    view = Lasagne().from_bytesio(io.BytesIO(b"\x80\x04]\x94."), "x.pkl")
    assert view.network() is None and view.tensors() == [] and view.graph()["nodes"] == []


@pytest.mark.skipif(not os.environ.get("LASAGNE_SAMPLE"), reason="set LASAGNE_SAMPLE to Netron's net2.pkl")
def test_public_model():
    view = Lasagne(tolerant=False).open_fpath(os.environ["LASAGNE_SAMPLE"])
    tensors = view.tensors()
    assert len(tensors) == 10 and not any(t["errors"] for t in tensors)
    assert all(len(view.tensor_data(t)) == t["nbytes"] for t in tensors)
    graph = view.graph()
    assert graph["errors"] == [] and len(graph["nodes"]) == 9 and len(graph["edges"]) == 8
    # Thousands of dicts here are keyed by objects that share each other; printing one key once took 50 GB.
    report = audit(view._extraction)
    assert report.ok, str(report)[:2000]
