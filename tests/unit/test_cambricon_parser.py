"""Cambricon offline models. See docs/formats/FORMAT-cambricon.md."""

import io
import os
import re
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
    assert found.functions() == [
        {"name": "", "inputs": [{"dims": [1, 3, 16, 24]}], "outputs": [{"dims": [1, 3, 48, 72]}]}
    ]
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
    assert first["inputs"][0] == {
        "dims": [4, 128, 64, 3], "name": "", "id": 1, "data_type": "float32", "dim_order": "NHWC", "quantize_position": 0, "quantize_scale": 0.5,
    }  # fmt: skip
    assert (second["name"], [t["dims"] for t in second["inputs"]], second["outputs"]) == ("subnet12", [[1, 2], [3]], [])
    assert [t["name"] for t in second["inputs"]] == ["x", ""]
    assert [(k["name"], k["function"], k["parallelism"], k["core_limit"], k["inst_data_split"]) for k in found.kernels()] == [
        ("subnet013", 0, 4, 4, True), ("subnet120", 1, 4, 4, True), ("k", 1, 1, 1, True),
    ]  # fmt: skip
    value = found._value()
    assert [f["cache_mode"] for f in value["functions"]] == [0, 1]
    meta = found.metadata()
    assert (meta["name"], meta["version"], meta["version_known"], meta["level"], meta["function_count"]) == (
        "net.cambricon",
        "2020-03-30",
        True,
        15,
        2,
    )
    assert meta["builds"] == [
        {"number": 40400, "commit": "e305678", "flags": 0x10000000},
        {"number": 70400, "commit": "ced9e6a", "flags": 0x10000000},
    ]
    code = value["functions"][0]["kernels"][0]["data"]
    assert bytes(code.value)[:4] == b"hdxf" and bytes(code.value)[-4:] == b"ZLYF"


def test_single_kernel_functions():
    """Model level 11 and below: each table row is one bare kernel, without descriptions of inputs and outputs."""
    found = view(fx.binary([fx.kernel(b"subnet01"), fx.kernel(b"subnet02", 1)], level=11))
    assert found.errors == []
    assert [(f["kind"], f["name"], f["inputs"]) for f in found._value()["functions"]] == [
        ("kernel", "", None),
        ("kernel", "", None),
    ]
    assert [k["name"] for k in found.kernels()] == ["subnet01", "subnet02"]


def test_version_before_the_extension():
    found = view(fx.binary(version=fx.OLD_VERSION_B))
    assert found.errors == []
    assert (found._value()["table"], found.metadata()["level"], found.metadata()["builds"]) == (0x400, None, None)
    assert [f["name"] for f in found.functions()] == ["subnet0", "subnet12"]


def test_unknown_version_is_read():
    found = view(fx.binary(version=bytes((20, 21, 1, 1))))
    assert (
        found.errors == []
        and found.metadata()["version_known"] is False
        and found.metadata()["version"] == "2021-01-01"
    )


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


def row(offset, size):
    return BINARY[:0x424] + struct.pack("<QQ", offset, size) + BINARY[0x434:]


FIRST = struct.unpack_from("<Q", BINARY, 0x424)[0]


def padded():
    """A graph with one byte too many before its end mark, its stored size made to agree."""
    raw = fx.graph()[:-5] + b"\0\0CDHB"
    return raw[:8] + struct.pack("<Q", len(raw)) + raw[16:]


@pytest.mark.parametrize(
    "raw",
    [
        b"\x7fMEG" + BINARY[4:],
        row(1 << 62, 1 << 62),
        row(8, 100),
        BINARY[:12] + b"\xff" * 4 + BINARY[16:],
        BINARY[:8] + bytes(4) + BINARY[12:],
        BINARY.replace(b"CDHB", b"CDHX", 1),
        BINARY.replace(b"ZLYF", b"ZLYX", 1),
        BINARY.replace(struct.pack("<I", 0x14260609), b"\0\0\0\0", 1),
        BINARY[:0x400] + struct.pack("<i", 5) + BINARY[0x404:],
        BINARY[: FIRST + 8] + struct.pack("<Q", 99) + BINARY[FIRST + 16 :],
        BINARY[: FIRST + 16] + b"\xff\xff\xff\x7f" + BINARY[FIRST + 20 :],
        BINARY[: FIRST + 20] + struct.pack("<Q", 7) + BINARY[FIRST + 28 :],
        BINARY.replace(struct.pack("<Q", 56) + struct.pack("<I", 0x14260609), struct.pack("<Q", 60) + struct.pack("<I", 0x14260609), 1),
        fx.binary([padded()]),
        TEXT[:0x99] + bytes(72) + TEXT[0xE1:],
        TEXT[:0xE1] + b"\x07" * 70000,
        TEXT[:0xE1] + b"\xff" * 300,
    ],
    ids=[
        "magic", "row", "low", "name", "count", "graph-end", "kernel-end", "tensor", "level", "graph-size", "kernels", "kernel-size",
        "tensor-size", "trailing", "blobs", "table", "short",
    ],
)  # fmt: skip
def test_hostile(raw):
    found = view(raw)
    assert found.errors and isinstance(found.errors[0], (pparse.UnsupportedFormatException, pparse.EndOfDataException))
    assert sum(r["length"] for r in found.regions()) in (0, len(raw))


SAMPLES = os.environ.get("PPARSE_CAMBRICON_SAMPLES")


@pytest.mark.skipif(SAMPLES is None, reason="PPARSE_CAMBRICON_SAMPLES: directory of the public files")
def test_public_models():
    folder = Path(SAMPLES)
    old = Cambricon().open_fpath(str(folder / "SR_face_x3_530x530.cambricon"))
    assert old.errors == [] and len(old.segments()) == 33 and old._value()["end"] == 177497
    assert old.functions()[0]["outputs"] == [{"dims": [1, 1, 1590, 1590]}]
    new = Cambricon().open_fpath(str(folder / "deepsort_4c4b_bgr_270_v140.cambricon"))
    assert new.errors == [] and new._value()["end"] == 5799340
    assert [(f["name"], f["inputs"][0]["dims"], f["outputs"][0]["dims"]) for f in new.functions()] == [
        ("subnet0", [4, 128, 64, 3], [4, 128])
    ]
    assert [(t["data_type"], t["id"]) for t in new.functions()[0]["inputs"] + new.functions()[0]["outputs"]] == [
        ("uint8", 1),
        ("float16", 183),
    ]
    assert [(k["name"], k["parallelism"]) for k in new.kernels()] == [("subnet01", 4)]
    assert (new.metadata()["version"], new.metadata()["level"]) == ("2020-03-30", 15)


def twins(path):
    """Shapes, ids, data types and the kernel name from a ``.cambricon_twins`` text that CNRT wrote beside the model."""
    text = path.read_text()
    shapes = [[int(n) for n in line.split(":")[1].split()] for line in text.splitlines() if "Shape(dim):" in line]
    ids = [int(line.split(":")[1]) for line in text.splitlines() if line.strip().startswith("Id:")]
    kinds = re.findall(r"Data type: CNRT_(\w+?)\s", text)
    kernel = re.search(r"Kernel header #0:\s+Name: (\S+)", text)
    return shapes, ids, [k.lower() for k in kinds], kernel.group(1) if kernel else None


# Models in public Docker images (see FORMAT-cambricon.md, Samples); each with the counts its twins file does not give.
IMAGE_MODELS = {
    "mnist.cambricon": (15, 4),
    "transformermlu220.cambricon": (15, 1),
    "transformermlu270.cambricon": (15, 1),
    "crnn_MLU270.cambricon": (15, 1),
    "resnet50_offline.cambricon": (13, 1),
    "inception-v3_int8_scale_dense_4batch_4core.cambricon": (13, 4),
}


@pytest.mark.skipif(SAMPLES is None, reason="PPARSE_CAMBRICON_SAMPLES: directory of the public files")
@pytest.mark.parametrize("name", sorted(IMAGE_MODELS))
def test_image_models_agree_with_their_twins_files(name):
    path = Path(SAMPLES) / name
    if not path.exists():
        pytest.skip(f"{name} not in {SAMPLES}")
    found = Cambricon().open_fpath(str(path))
    assert found.errors == [] and found._value()["end"] == path.stat().st_size
    level, parallelism = IMAGE_MODELS[name]
    (function,) = found.functions()
    tensors = function["inputs"] + function["outputs"]
    assert found.metadata()["level"] == level and [k["parallelism"] for k in found.kernels()] == [parallelism]
    assert 0.0 < found.coverage()["fraction"] < 0.01
    companion = path.with_name(name + "_twins")
    if companion.exists() and "kernel graph" in companion.read_text():
        shapes, ids, kinds, kernel = twins(companion)
        assert [t["dims"] for t in tensors] == shapes and [t["id"] for t in tensors] == ids
        assert [t["data_type"] for t in tensors] == kinds and found.kernels()[0]["name"] == kernel
