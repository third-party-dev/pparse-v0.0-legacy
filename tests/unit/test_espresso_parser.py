import io
import os
import struct
from pathlib import Path

import pytest
from fixtures_espresso import BLOBS, net, shape, weights
from format_checks import check_probe, check_truncation, sample

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.darknet import probe as darknet_probe
from thirdparty.pparse.lazy.espresso import claim, probe
from thirdparty.pparse.lib.identify import Rank
from thirdparty.pparse.view.espresso import Espresso


def write(tmp_path):
    for kind, data in (("net", net()), ("shape", shape()), ("weights", weights())):
        (tmp_path / f"model.espresso.{kind}").write_bytes(data)
    return tmp_path / "model.espresso.net"


def test_probe_and_no_false_positives():
    for name, data in (("net", net()), ("shape", shape()), ("weights", weights())):
        fname = f"model.espresso.{name}"
        assert probe(sample(data, fname)).rank == Rank.STRUCTURE
        check_probe(probe, {"espresso-net", "espresso-weights"}, [data], name=fname)
    assert darknet_probe(sample(weights(), "model.espresso.weights")) is None
    assert probe(sample(weights(), "other.weights")) is None
    assert probe(sample(b"pbze" + bytes(40), "m.espresso.net")).rank == Rank.MAGIC


def test_view_joins_the_three_files(tmp_path: Path):
    view = Espresso(tolerant=False).open_fpath(str(write(tmp_path)))
    tensors = {t["name"]: t for t in view.tensors()}
    conv = tensors["conv.blob_weights"]
    assert (conv["type"], conv["shape"], conv["nbytes"], conv["padding_bytes"]) == ("F32", [2, 3, 1, 1], 24, 0)
    bias = tensors["conv.blob_biases"]
    assert (bias["shape"], bias["nbytes"], bias["padding_bytes"]) == ([2], 8, 24)
    raw = weights()
    assert raw[conv["offset"] : conv["offset"] + conv["nbytes"]] == BLOBS[3] == conv["data"].value
    graph = view.graph()
    assert graph["inputs"] == ["image"] and graph["outputs"] == ["out"]
    assert graph["edges"] == [dict(producer=0, tensor="conv", consumer=1)]
    assert graph["shapes"] == {"conv": [1, 2, 4, 4]}
    assert view.metadata()["format_version"] == 200 and view.regions() == [] and view.complete


def test_missing_weights_keeps_metadata():
    view = Espresso(tolerant=False).from_bytesio(io.BytesIO(net()), "m.espresso.net")
    tensors = view.tensors()
    assert [t["shape"] for t in tensors] == [[2, 3, 1, 1], [2]] and all(t["offset"] is None for t in tensors)


def test_storage_cannot_leave_the_directory(tmp_path: Path):
    (tmp_path / "secret.bin").write_bytes(weights())
    inner = tmp_path / "inner"
    inner.mkdir()
    (inner / "m.espresso.net").write_bytes(net().replace(b"model.espresso.weights", b"../secret.bin"))
    view = Espresso(tolerant=False).open_fpath(str(inner / "m.espresso.net"))
    assert view.blobs() == {}


def test_compressed_net_is_opaque():
    view = Espresso(tolerant=False).from_bytesio(io.BytesIO(b"pbze" + bytes(40)), "m.espresso.net")
    assert view.regions()[0]["length"] == 44 and view.graph()["nodes"] == []


def test_claim_groups_the_set():
    from types import SimpleNamespace

    module = "thirdparty.pparse.lazy.espresso"
    entries = [
        SimpleNamespace(path=f"d/model.espresso.{k}", is_group=False, matches={module: object()})
        for k in ("net", "shape", "weights")
    ]
    (found,) = claim(SimpleNamespace(entries=entries))
    assert sorted(found.members) == ["shape", "weights"]


def test_truncation():
    check_truncation(Espresso, net(), "m.espresso.net")
    for cut in range(1, len(weights())):
        from thirdparty.pparse.view.espresso import _Part

        view = _Part("weights").from_bytesio(io.BytesIO(weights()[:cut]), "m.espresso.weights")
        assert view.errors and all(isinstance(e, pparse.EndOfDataException) for e in view.errors), cut


@pytest.mark.parametrize("patch", [(0, 1 << 62), (16, 1 << 62), (0, 1 << 19)])
def test_hostile_weights(patch):
    from thirdparty.pparse.view.espresso import _Part

    raw = bytearray(weights())
    struct.pack_into("<Q", raw, *patch)
    view = _Part("weights").from_bytesio(io.BytesIO(bytes(raw)), "m.espresso.weights")
    assert view.errors


@pytest.mark.skipif(not os.environ.get("ESPRESSO_SAMPLE_DIR"), reason="public sample not stored in the repository")
def test_public_squeezenet_sample():
    view = Espresso(tolerant=False).open_fpath(os.environ["ESPRESSO_SAMPLE_DIR"] + "/model.espresso.net")
    tensors = view.tensors()
    assert len(view.blobs()) == 104 and len(view.graph()["nodes"]) > 30 and view.regions() == []
    assert len(tensors) == 52 and all(t["shape"] and t["nbytes"] for t in tensors)
