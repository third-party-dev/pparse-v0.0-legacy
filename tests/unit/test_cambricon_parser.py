"""Cambricon offline models. See docs/formats/FORMAT-cambricon.md."""

import io
import os
import struct
from pathlib import Path

import fixtures_cambricon as fx
import pytest
from format_checks import check_probe, check_truncation, sample

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.cambricon import probe
from thirdparty.pparse.lib import Rank
from thirdparty.pparse.view.cambricon import Cambricon

TEXT, BINARY = fx.text(), fx.binary()


def view(raw):
    return Cambricon().from_bytesio(io.BytesIO(raw), "m.cambricon")


def test_probe():
    check_probe(probe, {"cambricon-text", "cambricon-binary"}, [TEXT, BINARY], "m.bin")
    assert probe(sample(TEXT, "m")).rank == Rank.MAGIC and "V1.01.001.170918" in probe(sample(TEXT, "m")).reason
    assert probe(sample(BINARY, "m")).rank == Rank.STRUCTURE
    assert probe(sample(BINARY[:64], "m")).rank == Rank.MAGIC
    assert probe(sample(b"\x7fELF" + bytes(60), "m")) is None
    assert probe(sample(b"junk" * 9, "m.cambricon")).rank == Rank.EXTENSION


def test_text_layout():
    found = view(TEXT)
    assert found.errors == []
    assert found.functions() == [{"name": "", "inputs": [{"dims": [1, 3, 16, 24]}], "outputs": [{"dims": [1, 3, 48, 72]}]}]
    assert [(s["kind"], s["address"], s["nbytes"]) for s in found.segments()] == [
        ("data", 0x10000, 32), ("data", 0x10100, 300), ("data", 0x10300, 64), ("code", 0x10400, 80), ("code", 0x10500, 80),
    ]  # fmt: skip
    assert bytes(found.segments()[1]["data"].value) == b"\x02" * 300
    assert bytes(found.segments()[4]["data"].value) == b"\x51\xed" * 40
    assert found.metadata()["version"] == fx.VERSION.decode()


def test_binary_layout():
    found = view(BINARY)
    assert found.errors == []
    first, second = found.functions()
    assert (first["name"], [t["dims"] for t in first["inputs"]], [t["dims"] for t in first["outputs"]]) == (
        "subnet0", [[4, 128, 64, 3]], [[4, 128]],
    )  # fmt: skip
    assert (second["name"], [t["dims"] for t in second["inputs"]], second["outputs"]) == ("subnet12", [[1, 2], [3]], [])
    assert found.metadata()["name"] == "net.cambricon"


@pytest.mark.parametrize("raw", [TEXT, BINARY], ids=["text", "binary"])
def test_regions(raw):
    found = view(raw)
    regions = found.regions()
    assert regions[0]["offset"] == 0 and sum(r["length"] for r in regions) == len(raw)
    assert [r["offset"] for r in regions[1:]] == [r["offset"] + r["length"] for r in regions[:-1]]
    assert 0 < found.coverage()["fraction"] < 1
    assert view(raw + b"tail").regions()[-1]["kind"] == "opaque"


@pytest.mark.parametrize("raw", [TEXT, BINARY], ids=["text", "binary"])
def test_truncated(raw):
    check_truncation(Cambricon, raw, "m.cambricon")


def pointer(offset, size):
    return BINARY[:0x424] + struct.pack("<QQ", offset, size) + BINARY[0x434:]


@pytest.mark.parametrize(
    "raw",
    [
        b"\x7fMEG" + BINARY[4:],
        pointer(1 << 62, 1 << 62),
        pointer(8, 100),
        BINARY[:12] + b"\xff" * 4 + BINARY[16:],
        BINARY.replace(b"CDHB", b"CDHX"),
        BINARY.replace(b"ZLYF", b"ZLYX"),
        BINARY.replace(struct.pack("<I", 0x14260609), b"\0\0\0\0"),
        BINARY[:0x444] + b"\xff\xff\xff\xff" + BINARY[0x448:],
        BINARY[:0x448] + b"\xff" * 8 + BINARY[0x450:],
        TEXT[:0x99] + bytes(72) + TEXT[0xE1:],
        TEXT[:0xE1] + b"\x07" * 70000,
        TEXT[:0xE1] + b"\xff" * 300,
    ],
    ids=["magic", "pointer", "low", "name", "body", "function", "tensor", "functions", "size", "blobs", "table", "short"],
)
def test_hostile(raw):
    found = view(raw)
    assert found.errors and isinstance(found.errors[0], (pparse.UnsupportedFormatException, pparse.EndOfDataException))
    assert sum(r["length"] for r in found.regions()) in (0, len(raw))


@pytest.mark.skipif("PPARSE_CAMBRICON_SAMPLES" not in os.environ, reason="PPARSE_CAMBRICON_SAMPLES: directory of the two public files")
def test_public_models():
    folder = Path(os.environ["PPARSE_CAMBRICON_SAMPLES"])
    old = Cambricon().open_fpath(str(folder / "SR_face_x3_530x530.cambricon"))
    assert old.errors == [] and len(old.segments()) == 33 and old._value()["end"] == 177497
    assert old.functions()[0]["outputs"] == [{"dims": [1, 1, 1590, 1590]}]
    new = Cambricon().open_fpath(str(folder / "deepsort_4c4b_bgr_270_v140.cambricon"))
    assert new.errors == [] and new._value()["end"] == 5799340
    assert [(f["name"], f["inputs"][0]["dims"], f["outputs"][0]["dims"]) for f in new.functions()] == [("subnet0", [4, 128, 64, 3], [4, 128])]
