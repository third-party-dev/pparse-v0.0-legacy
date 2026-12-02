"""SplicedData / Spliced provenance tests (PLAN-checkpoints-1-codecs, phase 1c)."""

from __future__ import annotations

import io

import pytest
from pparse_fixtures import bytes_extraction

import thirdparty.pparse.lib as pparse

PAYLOAD = bytes(range(256)) * 4


def _source() -> pparse.BytesIoData:
    return pparse.BytesIoData(io.BytesIO(PAYLOAD))


def test_pieces_and_holes_read_across_edges() -> None:
    sp = pparse.SplicedData(_source())
    sp.add(10, 5)
    sp.add_zeros(3)
    sp.add(100, 4)
    sp.finalize()
    expected = PAYLOAD[10:15] + b"\0\0\0" + PAYLOAD[100:104]
    assert sp.length == len(expected)
    cur = sp.open(0)
    assert cur.peek(sp.length) == expected
    for start in range(len(expected)):
        for n in range(len(expected) - start + 1):
            assert sp.open(start).peek(n) == expected[start : start + n]


def test_adjacent_pieces_coalesce() -> None:
    sp = pparse.SplicedData(_source())
    sp.add(0, 4)
    sp.add(4, 4)
    sp.add_zeros(2)
    sp.add_zeros(2)
    assert sp.pieces == [(0, 0, 8), (1, 0, 4)]


def test_growth_raises_end_of_data_until_finalized() -> None:
    sp = pparse.SplicedData(_source())
    sp.add(0, 4)
    with pytest.raises(pparse.EndOfDataException):
        sp.open(0).peek(8)
    assert sp.open(0).peek(4) == PAYLOAD[:4]
    sp.add(8, 4)
    assert sp.open(0).peek(8) == PAYLOAD[:4] + PAYLOAD[8:12]
    sp.finalize()
    assert sp.open(6).peek(100) == PAYLOAD[10:12]  # short read once final
    with pytest.raises(ValueError):
        sp.add(0, 1)


def test_large_hole_costs_no_memory_until_read() -> None:
    sp = pparse.SplicedData(_source())
    sp.add_zeros(1 << 40)
    sp.add(0, 4)
    sp.finalize()
    assert sp.length == (1 << 40) + 4
    assert sp.open(1 << 40).peek(4) == PAYLOAD[:4]
    assert sp.open((1 << 40) - 2).peek(6) == b"\0\0" + PAYLOAD[:4]


def test_truncated_source_raises_end_of_data() -> None:
    sp = pparse.SplicedData(pparse.BytesIoData(io.BytesIO(b"abc")))
    sp.add(0, 10)
    with pytest.raises(pparse.EndOfDataException):
        sp.open(0).peek(10)


def test_bad_pieces_rejected() -> None:
    with pytest.raises(ValueError):
        pparse.SplicedData(None).add(0, 1)
    with pytest.raises(ValueError):
        pparse.SplicedData(_source()).add(-1, 1)


def _spliced_extraction(complete: bool = True) -> tuple:
    parent = bytes_extraction(PAYLOAD, "parent.bin")
    sp = pparse.SplicedData(parent.data())
    sp.add(10, 5)
    sp.add_zeros(3)
    sp.add(100, 4)
    if complete:
        sp.finalize()
    child = pparse.BytesExtraction(
        name="spliced.bin", reader=pparse.Range(sp.open(), sp.length), provenance=pparse.Spliced(parent)
    )
    parent.add_child(child)
    return parent, child, sp


@pytest.mark.parametrize("complete", [True, False])
def test_xml_round_trip(complete: bool) -> None:
    parent, child, sp = _spliced_extraction(complete)
    xml = pparse.save_xml_string(parent)
    assert 'type="Spliced"' in xml and 'version="2"' in xml
    imported = pparse.load_xml(xml.encode())
    got = imported.children()[0]
    data = got.data()
    assert isinstance(data, pparse.SplicedData) and isinstance(got.provenance(), pparse.Spliced)
    assert data.pieces == sp.pieces and data.complete is complete
    assert data.open(0).peek(data.length) == PAYLOAD[10:15] + b"\0\0\0" + PAYLOAD[100:104]


# ----- session B review fixes -----


def test_xml_complete_accepts_xsd_boolean_one() -> None:
    parent, _, _ = _spliced_extraction(True)
    xml = pparse.save_xml_string(parent).replace('complete="true"', 'complete="1"')
    assert pparse.load_xml(xml.encode()).children()[0].data().complete is True


@pytest.mark.parametrize(
    "edit",
    [
        lambda xml: xml.replace('complete="true"', 'complete="yes"'),
        lambda xml: xml.replace('encoding="u64le-triples+zlib+base64">', 'encoding="u64le-triples+zlib+base64">AAAA'),
    ],
)
def test_xml_malformed_spliced_raises_import_error(edit) -> None:
    parent, _, _ = _spliced_extraction(True)
    with pytest.raises((pparse.XmlImportError, pparse.XmlVerifyError)):
        pparse.load_xml(edit(pparse.save_xml_string(parent)).encode())


def test_xml_piece_past_source_end_is_rejected() -> None:
    parent = bytes_extraction(PAYLOAD, "parent.bin")
    sp = pparse.SplicedData(parent.data())
    sp.add(len(PAYLOAD) - 2, 4)
    sp.finalize()
    child = pparse.BytesExtraction(name="s.bin", reader=pparse.Range(sp.open(), sp.length), provenance=pparse.Spliced(parent))
    parent.add_child(child)
    with pytest.raises(pparse.XmlVerifyError):
        pparse.load_xml(pparse.save_xml_string(parent).encode())


def test_derived_gzip_needs_version_2() -> None:
    import gzip

    body = b"hello world" * 10
    raw = gzip.compress(body, mtime=0)
    parent = bytes_extraction(raw, "x.gz")
    data = pparse.DerivedData(parent.data(), "gzip", 0, len(raw), len(body))
    child = pparse.BytesExtraction(
        name="x", reader=pparse.Range(data.open(), data.length), provenance=pparse.Derived(parent, "gzip", 0, len(raw))
    )
    parent.add_child(child)
    assert 'version="2"' in pparse.save_xml_string(parent)
