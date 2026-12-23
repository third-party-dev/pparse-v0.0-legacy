"""IMGDNN identification (FORMAT-imgdnn.md): magic only, one opaque region."""

import io

import pytest
from format_checks import check_probe, check_truncation, sample

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.imgdnn import probe
from thirdparty.pparse.lib.identify import Rank
from thirdparty.pparse.view.imgdnn import Imgdnn

RAW = b"IMGDNN" + bytes(range(250))


def test_probe():
    check_probe(probe, {"imgdnn"}, [RAW], name="model.dnn")
    assert probe(sample(RAW, "x.bin")).rank == Rank.MAGIC
    assert probe(sample(b"IMGDN", "x.dnn")) is None


def test_one_opaque_region():
    view = Imgdnn(tolerant=False).from_bytesio(io.BytesIO(RAW), "m.dnn")
    assert view.regions() == [dict(kind="opaque", name="imgdnn_data", offset=0, length=len(RAW),
                                   evidence="undocumented layout; only the 6-byte magic is known")]
    assert view.coverage()["fraction"] == 0.0 and view.metadata()["size"] == len(RAW)


def test_wrong_magic_is_refused():
    with pytest.raises(pparse.UnsupportedFormatException):
        Imgdnn(tolerant=False).from_bytesio(io.BytesIO(b"NOTDNN" + bytes(10)), "m.dnn")


def test_truncation():
    check_truncation(Imgdnn, RAW, "m.dnn")
