"""NPY/NPZ identification, lazy data and static pickle handling."""

import io
import zipfile

import numpy as np
import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.lazy.numpy import probe
from thirdparty.pparse.scan import scan
from thirdparty.pparse.view.numpy import Numpy

from fixtures_numpy import npy_bytes, npy_header, npz_bytes
from pparse_fixtures import pytorch_zip_bytes


def match(raw, name):
    return probe(ProbeInput(name, name, len(raw), raw[:4096], raw[-4096:] if len(raw) > 4096 else b"",
                            read_at=lambda start, length: raw[start : start + length]))


def open_numpy(raw, name=None):
    return Numpy(tolerant=False).from_bytesio(io.BytesIO(raw), fname=name)


def test_probe_version_and_zip_specialization():
    assert match(npy_bytes(version=(2, 0)), "data").reason == "NPY magic v2.0"
    assert match(b"\x93NUMPY", "data").rank == Rank.MAGIC
    archive = npz_bytes(weight=np.arange(4))
    assert match(archive, "data.zip").rank == Rank.STRUCTURE
    assert match(npz_bytes(), "empty.npz").rank == Rank.STRUCTURE
    assert match(npz_bytes(), "empty.zip") is None
    assert match(pytorch_zip_bytes(), "data.npz") is None
    mixed = io.BytesIO()
    with zipfile.ZipFile(mixed, "w") as archive:
        archive.writestr("weights.npy", npy_bytes())
        archive.writestr("README", "archive notes")
    assert match(mixed.getvalue(), "data.npz") is None
    with pytest.raises(pparse.UnsupportedFormatException, match="without the .npy"):
        open_numpy(mixed.getvalue(), "data.npz")


@pytest.mark.parametrize(
    ("version", "array"),
    [
        ((1, 0), np.asfortranarray(np.arange(6, dtype=">f4").reshape(2, 3))),
        ((1, 0), np.array(7, dtype="<i8")),
        ((1, 0), np.array([1 + 2j], dtype=">c16")),
        ((1, 0), np.array(["2026-12-15"], dtype="datetime64[D]")),
        ((1, 0), np.empty((2, 0, 3), dtype="<i2")),
        ((1, 0), np.empty(2, dtype="V0")),
        ((2, 0), np.zeros(2, dtype=np.dtype([("flag", "u1"), ("pair", ">i2", (2,))], align=True))),
        ((2, 0), np.zeros(1, dtype=[((123, "field"), "<u2"), ((("a", "b"), "pair"), "<u4")])),
        ((3, 0), np.zeros(2, dtype=[("λ", "<U2"), ("nested", [("count", "<u4")])])),
    ],
)
def test_numpy_oracle(version, array):
    raw = npy_bytes(array, version)
    expected = np.load(io.BytesIO(raw), allow_pickle=False)
    view = open_numpy(raw)
    root = view.root_node()
    assert root.value["metadata"]["version"] == version
    tensor = view.tensor()
    node = tensor.record["data"]
    assert not node.is_complete()
    assert tensor.get_shape() == list(expected.shape)
    assert tensor.get_data_bytes() == raw[tensor.record["offset"] :]
    parsed = tensor.as_numpy()
    assert parsed.dtype == expected.dtype
    assert parsed.flags.f_contiguous == expected.flags.f_contiguous
    np.testing.assert_array_equal(parsed, expected)
    assert view.coverage()["known"] + view.coverage()["padding"] == len(raw)
    assert audit(view._extraction).ok


@pytest.mark.parametrize("deflated", [False, True])
def test_npz_members_and_scanner(tmp_path, deflated):
    array = np.arange(6, dtype=">i2").reshape(2, 3)
    raw = npz_bytes(deflated, **{"layer/weight": array, "objects": np.array([None], dtype=object)})
    path = tmp_path / "weights.npz"
    path.write_bytes(raw)
    view = Numpy(tolerant=False).open_fpath(str(path))
    assert view.array_names() == ["layer/weight", "objects"]
    members = view._extraction.children()
    assert all(not child.results() for child in members)
    assert isinstance(members[0].provenance(), pparse.Derived if deflated else pparse.Slice)
    np.testing.assert_array_equal(view.tensor("layer/weight").as_numpy(), array)
    assert view.object_pickle("objects").is_complete()
    assert audit(view._extraction).ok

    result = scan(str(tmp_path))
    assert len([path for path in result.extractions if path.endswith("/layer/weight.npy")]) == 1
    weight = next(ex for path, ex in result.extractions.items() if path.endswith("/layer/weight.npy"))
    assert "numpy" in weight.results()
    object_payload = next(ex for path, ex in result.extractions.items() if path.endswith("/objects.npy/objects.pkl"))
    assert object_payload.results()["pkl"].is_complete()


def test_empty_archive(tmp_path):
    raw = npz_bytes()
    view = open_numpy(raw, "empty.npz")
    assert view.complete and view.array_names() == []
    (tmp_path / "empty.npz").write_bytes(raw)
    result = scan(str(tmp_path))
    assert len(result.extractions) == 1


def test_structured_object_payload_stays_lazy():
    view = open_numpy(npy_bytes(np.array([(None,)], dtype=[("field", object)])))
    root = view.root_node().value
    assert root["tensor"]["hasobject"]
    assert root["tensor"]["nbytes"] is None
    assert not view._extraction.children()[root["pickle_child"]].results()
    with pytest.raises(ValueError, match="no bounded raw"):
        view.tensor().as_numpy()
    assert view.object_pickle().is_complete()
    assert root["regions"][-1]["kind"] == "embedded"


@pytest.mark.parametrize("value", [
    "+1", "0x01", "1e20", "-1", "2 ** 62", "True", "1_000", "9999999999999999999",
])
def test_rejects_invalid_dimensions(value):
    raw = npy_header(f"{{'descr':'<f4','fortran_order':False,'shape':({value},)}}")
    with pytest.raises(pparse.UnsupportedFormatException, match="invalid NPY header"):
        open_numpy(raw)


@pytest.mark.parametrize("text", [
    "{'descr': __import__('sys'), 'fortran_order':False,'shape':(1,)}",
    "{'descr':'<f4','descr':'<f4','fortran_order':False,'shape':(1,)}",
    "{'descr':'<f4','fortran_order':0,'shape':(1,)}",
    "{'descr':'<f4','fortran_order':False,'shape':(1)}",
    "{'descr':" + "[" * 80 + "]" * 80 + ",'fortran_order':False,'shape':(1,)}",
    "{'descr':'<f8','fortran_order':False,'shape':(9223372036854775807,)}",
])
def test_rejects_invalid_headers(text):
    with pytest.raises(pparse.UnsupportedFormatException, match="invalid NPY header"):
        open_numpy(npy_header(text))


def test_rejects_oversized_header_length():
    with pytest.raises(pparse.UnsupportedFormatException, match="header length"):
        open_numpy(b"\x93NUMPY\x02\x00\xff\xff\xff\xff")


def test_regions_and_legacy_integer_suffix():
    raw = npy_header("{'descr':'|u1','fortran_order':False,'shape':(2L,)}", b"12xyz")
    view = open_numpy(raw)
    assert view.tensor().get_data_bytes() == b"12"
    trailing = view.root_node().value["regions"][-1]
    assert (trailing["kind"], trailing["offset"], trailing["length"]) == ("opaque", len(raw) - 3, 3)
    unknown = open_numpy(b"\x93NUMPY\x09\x00data")
    assert unknown.root_node().value["regions"][0]["length"] == 4
    unknown_dtype = open_numpy(npy_header("{'descr':'|T16','fortran_order':False,'shape':(1,)}", b"text"))
    assert unknown_dtype.root_node().value["tensor"]["nbytes"] is None
    assert unknown_dtype.root_node().value["regions"][-1]["name"] == "unknown dtype payload"


def test_python2_short_binstring_is_inspected_as_bytes():
    # Protocol 2 with Python 2's SHORT_BINSTRING and non-ASCII literal bytes.
    raw = npy_header("{'descr':'|O8','fortran_order':False,'shape':(1,)}", b"\x80\x02U\x02\xe4\xb8.\n")
    root = open_numpy(raw).object_pickle()
    assert root.is_complete()
    assert root.value[0].value[-1] == b"\xe4\xb8"


def test_numpy_probe_does_not_claim_other_parser_fixtures():
    from test_load_order import CASES

    for key, case in CASES.items():
        if not key.startswith("numpy-"):
            assert match(case.doc, case.name) is None, key


def test_large_v2_header_and_structured_xml_round_trip():
    fields = [(f"field_{i:04d}", "u1") for i in range(4500)]
    array = np.zeros(1, dtype=fields)
    raw = npy_bytes(array, version=(2, 0))
    view = open_numpy(raw)
    assert view.root_node().value["header_length"] > 65535
    np.testing.assert_array_equal(view.tensor().as_numpy(), array)

    small = open_numpy(npy_bytes(np.zeros(1, dtype=[("計数", ">u4", (2,))]), version=(3, 0)))
    state = pparse.save_xml_string(small._extraction, fidelity="resume")
    restored = Numpy(extraction=pparse.load_xml(state.encode()), tolerant=False)
    assert restored.tensor().record["descr"] == small.tensor().record["descr"]
    np.testing.assert_array_equal(restored.tensor().as_numpy(), small.tensor().as_numpy())
