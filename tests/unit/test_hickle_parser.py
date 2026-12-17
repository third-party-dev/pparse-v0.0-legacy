"""Verify the Hickle convention with real v3, v4 and v5 HDF5 fixtures."""

import io

import pytest

import thirdparty.pparse.lib as pp
from pparse_fixtures import DATA_DIR, bytes_extraction, roundtrip
from thirdparty.pparse.lazy.hdf5 import configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.hickle import Hickle

DATA = DATA_DIR / "hickle"


@pytest.mark.parametrize(("name", "version", "arrs", "opaque"), [
    ("v3", "3.4.8", 1, 0), ("v4", "4.0.4", 3, 1), ("v5", "5.0.4", 2, 4),
])
def test_hickle_oracles(name, version, arrs, opaque):
    path = DATA / f"{name}.hkl"
    body = path.read_bytes()
    match = probe(ProbeInput("unnamed.h5", "unnamed.h5", len(body), body[:4096]))
    assert match.rank == Rank.STRUCTURE and match.label == "Hickle" and version in match.reason

    view = Hickle(tolerant=False).open_fpath(str(path))
    assert view.complete and view.metadata()["version"] == version
    assert len(view.tensors()) == arrs
    w = view.tensor("w")
    assert w.get_shape() == [2, 3] and w.get_type() == "F32"
    assert w.as_array() == [[0, 1, 2], [3, 4, 5]]
    entries = view.opaque_regions()
    assert len(entries) == opaque
    for entry in entries:
        assert entry["kind"] == "opaque"
        assert 0 < entry["offset"] < entry["offset"] + entry["length"] <= len(body)
    if name == "v5":
        alias, = [obj for obj in view.objects() if obj["kind"] == "alias"]
        assert alias["target"] == '/data/"w"'
    report = audit(view._extraction)
    assert report.ok, str(report)


def test_hickle_rejects_other_hdf5():
    path = DATA_DIR / "hdf5" / "earliest.h5"
    raw = path.read_bytes()
    assert probe(ProbeInput("x.hkl", "x.hkl", len(raw), raw[:4096])).label == "HDF5 data"
    view = Hickle().open_fpath(str(path))
    assert isinstance(view.errors[0], pp.UnsupportedFormatException)
    assert view.tensors() == []


@pytest.mark.parametrize("cut", [4, 140, 2000, 5000, 10000])
def test_hickle_container_resume(cut):
    raw = (DATA / "v5.hkl").read_bytes()
    data = pp.SplicedData(bytes_extraction(raw).data())
    data.add(0, cut)
    extraction = pp.BytesExtraction("cut.hkl", reader=pp.Range.open_ended(data.open()))
    root = configure_pparser(defer_bytes=0)(extraction).new_result_root()
    try:
        root.load()
    except pp.EndOfDataException:
        pass
    data.add(cut, len(raw) - cut)
    data.finalize()
    root.load()
    assert Hickle(extraction=extraction).tensor("w").as_array()[1] == [3, 4, 5]


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_hickle_nested_xml(fidelity):
    body = (DATA / "v5.hkl").read_bytes()
    data = bytes_extraction(b"head" + body + b"tail").data()
    extraction = pp.BytesExtraction("x.hkl", reader=pp.Range(data.open(4), len(body)))
    root = configure_pparser(defer_bytes=0)(extraction).new_result_root()
    root.load()
    view = Hickle(extraction=extraction)
    assert view.tensor("w").get_type() == "F32"
    assert view.opaque_regions()[0]["offset"] == 21119
    first, _, second = roundtrip(extraction, fidelity=fidelity)
    assert first == second


def test_hickle_probe_rejects_truncated_attribute_values():
    raw = (DATA / "v5.hkl").read_bytes()[:95]
    view = Hickle().from_bytesio(io.BytesIO(raw))
    assert not view.complete
