"""Raw and compressed table traversal against TensorFlow lab fixtures."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fixtures_tf_table import SERVING_INDEX, SERVING_SHARD, V1_SLICED, V2_SLICED, V2_SLICED_SHARD
from pparse_fixtures import bytes_extraction, roundtrip

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.codecs.snappy import SnappyRawCodec
from thirdparty.pparse.lazy.tf_table import configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.codecs import UnknownCodecError
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.tf_table import TfTable


@pytest.mark.parametrize("raw", [SERVING_INDEX, V1_SLICED, V2_SLICED])
def test_bounded_probe(raw: bytes) -> None:
    match = probe(ProbeInput("x", "x", len(raw), b"", raw[-48:]))
    assert match.rank == Rank.STRUCTURE
    assert match.label == "sorted-string table"
    assert probe(ProbeInput("x.ckpt", "x", len(raw), raw[:-1], raw[-48:-1])) is None
    assert probe(ProbeInput("x.ckpt", "x", None, raw)) is None


def test_compressed_serving(tmp_path: Path) -> None:
    index = tmp_path / "variables.index"
    index.write_bytes(SERVING_INDEX)
    shard = tmp_path / "variables.data-00000-of-00001"
    shard.write_bytes(SERVING_SHARD)
    obj = TfTable(tolerant=False).open_fpath(str(index))
    assert list(SnappyRawCodec().decompress(SERVING_INDEX[:87]))[-4:] == [1, 0, 0, 0]
    coverage = obj.coverage()
    assert coverage["framing_and_keys"] == 85
    assert next(iter(coverage["decoded"].values()))["framing_and_keys"] == 31
    assert [key for key, _ in obj.entries()] == [b"", b"a", b"a2", b"b", b"c", b"c2"]
    ckpt = obj.checkpoint()
    assert ckpt.version == 2
    assert [float(ckpt.tensor(k)) for k in ckpt.tensors] == [0.5, 0.5, 2, 3, 3]
    shard.write_bytes(b"\x00" * len(SERVING_SHARD))
    with pytest.raises(pparse.UnsupportedFormatException, match="CRC32C"):
        ckpt.tensor("a")


def test_unavailable_codec_and_damaged_block(monkeypatch: pytest.MonkeyPatch) -> None:
    from thirdparty.pparse.lib import codecs

    def absent(name: str):
        raise UnknownCodecError(name)

    monkeypatch.setattr(codecs, "codec", absent)
    obj = TfTable(tolerant=False).from_bytesio(io.BytesIO(SERVING_INDEX))
    assert obj.coverage()["framing_and_keys"] == 85
    assert obj.coverage()["opaque"][0]["evidence"] == "raw Snappy codec unavailable"
    assert list(obj.entries()) == []
    obj = TfTable(tolerant=False).from_bytesio(io.BytesIO(b"\x00" + SERVING_INDEX[1:]))
    assert [block["checksum"] for block in obj.blocks()] == ["verified", "verified", "mismatch"]


def test_v1_v2_slices_and_missing_shards(tmp_path: Path) -> None:
    obj = TfTable(tolerant=False).from_bytesio(io.BytesIO(V1_SLICED))
    v1 = obj.checkpoint()
    assert v1.version == 1
    assert v1.tensor("split").tolist() == [[0, 1], [2, 3], [4, 5], [6, 7]]
    index = tmp_path / "model.index"
    index.write_bytes(V2_SLICED)
    obj = TfTable(tolerant=False).open_fpath(str(index))
    v2 = obj.checkpoint()
    assert v2.version == 2
    assert v2.shard_range(v2.tensors[b"split"]["parts"][0][1])["kind"] == "missing"
    (tmp_path / "model.data-00000-of-00001").write_bytes(V2_SLICED_SHARD)
    assert v2.tensor("split").tolist() == v1.tensor("split").tolist()
    result = Scanner(ScanConfig()).scan(str(tmp_path))
    group, = result.groups.values()
    assert TfTable(group.extraction).checkpoint().tensor("split").tolist() == v1.tensor("split").tolist()


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
@pytest.mark.parametrize("raw", [V2_SLICED, SERVING_INDEX])
def test_xml_and_audit(raw: bytes, fidelity: str) -> None:
    data = bytes_extraction(b"header" + raw + b"footer", "source").data()
    parser = configure_pparser().from_reader(pparse.Range(data.open(6), len(raw)))
    parser.new_result_root().load()
    first, _, second = roundtrip(parser.source(), fidelity=fidelity)
    assert first == second
    report = audit(parser.source())
    assert report.ok, str(report)
