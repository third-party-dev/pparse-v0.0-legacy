import io
import struct

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.cli.pparse_tensorrt import register_pparse_tensorrt
from thirdparty.pparse.lazy.tensorrt import INFO, configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import PROBE_HEAD, ProbeInput, Rank
from thirdparty.pparse.view.tensorrt import TensorRT

from fixtures_tensorrt import ftrt, modern_plan, ptrt, wrapped
from load_harness import growing_extraction
from pparse_fixtures import bytes_extraction, safetensors_bytes


def identify(data, name="fixture.bin", head=None):
    return probe(ProbeInput(name, name, len(data), data[:PROBE_HEAD] if head is None else head))


def load(extraction):
    root = configure_pparser()(extraction).new_result_root()
    root.load()
    return root


def view(data):
    return TensorRT(tolerant=False).from_bytesio(io.BytesIO(data))


@pytest.mark.parametrize("revision", [0, 0x60])
def test_raw_ptrt(revision):
    raw = ptrt(revision)
    obj = view(raw)
    value = obj.root_node().value
    assert identify(raw).rank == Rank.STRUCTURE
    assert value["header"]["serialization_revision"] == revision
    assert value["header"]["size"] == len(raw)
    assert value["coverage"]["known"] == (28 if revision == 0 else 24)
    assert value["coverage"]["opaque"] == len(raw) - value["coverage"]["known"]
    body = next(region for region in obj.regions() if region["kind"] == "opaque")
    assert obj.region_reader(body).peek(1000) == raw[body["offset"]:body["offset"] + body["length"]]


@pytest.mark.parametrize("sections", [
    [(b"NGNE", ptrt())],
    [(b"NGNE", ptrt(0xEF)), (b"THGW", b"weights")],
    [(b"NGNE", ptrt(0xF0)), (b"THGW", b"weights"), (b"DATA", b"value")],
])
def test_ftrt_directory_and_coverage(sections):
    data = ftrt(sections)
    value = view(data).root_node().value
    assert identify(data).rank == Rank.STRUCTURE
    assert value["header"]["producer"] == [10, 8, 0, 43]
    assert value["header"]["word_at_28"] == b"rtrt"
    assert value["header"]["section_count"] == len(sections)
    assert value["sections"][0]["header"]["body_size"] == 9
    assert value["metadata"]["tensorrt_version"] == "10.8.0.43"
    end = 0
    for region in value["regions"]:
        assert region["offset"] == end
        end += region["length"]
    assert end == len(data)
    coverage = value["coverage"]
    assert coverage["total"] == sum(coverage[key] for key in ("known", "opaque", "padding", "embedded"))


def test_wrapped_and_nonzero_source_offset():
    raw = wrapped(modern_plan())
    enclosing = bytes_extraction(b"prefix" + raw + b"suffix")
    child = pparse.BytesExtraction.child_of(enclosing, "wrapped.engine", pparse.Range(enclosing.data().open(6), len(raw)))
    root = load(child)
    value = root.value
    base = 4 + struct.unpack_from("<i", raw)[0]
    assert value["plan_offset"] == base
    assert value["metadata"]["exporter"]["names"]["0"] == "café"
    assert value["metadata"]["tensorrt_version"] == "10.13.3.9"
    assert value["sections"][0]["offset"] == base + 104
    pe, = child.children()
    assert pe.provenance().offset == 6 + base + 104
    assert pe.open().peek(2) == b"MZ"
    root.load()
    assert child.children() == [pe]
    assert audit(enclosing).ok


def test_probe_rank_discrimination():
    for sample in (b"ftrt", b"ptrt", b"ptrt" + bytes([17, 0, 0, 0]) + b"payload"):
        assert identify(sample).rank == Rank.MAGIC
    data = wrapped(modern_plan())
    base = 4 + struct.unpack_from("<i", data)[0]
    assert identify(data, head=data[:base + 49]).rank == Rank.MAGIC
    assert identify(data, "wrapped.engine", data[:base - 1]).rank == Rank.EXTENSION
    assert identify(data).rank == Rank.STRUCTURE
    assert identify(data, head=memoryview(data)).rank == Rank.STRUCTURE
    assert "10.13.3.9" in identify(data).reason
    assert "revision 0x60" in identify(ptrt(0x60)).reason
    assert identify(b"IMOD" + bytes(128), "other.engine").rank == Rank.EXTENSION
    assert identify(safetensors_bytes({"x": (1,)}), "other.engine").rank == Rank.EXTENSION
    bad = struct.pack("<i", 7) + b"{bad!!}" + ptrt()
    assert identify(bad, "other.engine").rank == Rank.EXTENSION
    with pytest.raises(pparse.UnsupportedFormatException):
        view(bad)


def test_other_registered_format_fixtures():
    from test_load_order import CASES

    for case in CASES.values():
        if case.key != "tensorrt":
            match = identify(case.doc, case.name)
            assert match is None or match.rank == Rank.EXTENSION, case.name


def test_large_wrapper_keeps_the_plan_accessible():
    raw = wrapped(ptrt(), {"description": " " * PROBE_HEAD})
    obj = view(raw)
    wrapper = next(obj.regions())
    assert wrapper["kind"] == "opaque" and wrapper["length"] > PROBE_HEAD
    assert obj.root_node().value["header"]["magic"] == "ptrt"
    assert obj.metadata == {}
    assert identify(raw, "wrapped.engine").rank == Rank.EXTENSION


@pytest.mark.parametrize("cut", [0, 3, 16, 58, 75, 113, 200, -9, -1])
def test_resume(cut):
    raw = wrapped(modern_plan())
    cut %= len(raw)
    buffer, ex = growing_extraction(raw, cut, "fixture.engine")
    root = configure_pparser()(ex).new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    buffer.seek(0, io.SEEK_END)
    buffer.write(raw[cut:])
    root.load()
    assert root.value == view(raw).root_node().value
    assert len(ex.children()) == 1


@pytest.mark.parametrize("revision", [0, 0x60])
def test_truncated_ptrt_resumes(revision):
    raw = ptrt(revision)
    buffer, ex = growing_extraction(raw, len(raw) - 1, "raw.trt")
    root = configure_pparser()(ex).new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    buffer.seek(0, io.SEEK_END)
    buffer.write(raw[-1:])
    root.load()
    assert root.value == view(raw).root_node().value


def test_hostile_directory_is_bounded_and_retry_stable():
    raw = modern_plan()
    for offset, amount in [(8, 1 << 62), (40, 1), (48, 1 << 60), (64, 104)]:
        damaged = bytearray(raw)
        struct.pack_into("<Q", damaged, offset, amount)
        assert identify(damaged).rank == Rank.MAGIC
        ex = bytes_extraction(damaged)
        root = configure_pparser()(ex).new_result_root()
        with pytest.raises(pparse.UnsupportedFormatException):
            root.load()
        sections = list(root._value["sections"])
        with pytest.raises(pparse.UnsupportedFormatException):
            root.load()
        assert root._value["sections"] == sections
        assert not ex.children()


def test_invalid_trailer_gap_and_embedded_extent_follow_opaque_path():
    raw = bytearray(modern_plan())
    raw[104:106] = b"NO"  # NAEL is present but its own signature does not match.
    thgw = struct.unpack_from("<Q", raw, 88)[0]
    raw[thgw - 1] = 1
    raw[-1] ^= 1
    obj = view(raw)
    regions = list(obj.regions())
    assert any(r["name"] == "NAEL" and r["kind"] == "opaque" for r in regions)
    assert any(r["name"] == "gap" and r["kind"] == "opaque" for r in regions)
    assert regions[-1]["name"] == "ftrt tail"
    assert not obj._extraction.children()


def test_unknown_revisions_and_directory_tags():
    raw = b"ptrt" + struct.pack("<I", 43) + b"opaque"
    obj = view(raw)
    assert [(r["kind"], r["length"]) for r in obj.regions()] == [("known", 8), ("opaque", 6)]
    payload = view(ftrt([(b"XY\xffZ", raw), (b"NGNE", raw)]))
    assert payload.root_node().value["sections"][0]["tag"] == b"XY\xffZ"
    assert payload.root_node().value["sections"][1]["header"]["serialization_revision"] == 43


def test_scanner_and_cli(tmp_path, capsys):
    from argparse import ArgumentParser
    from thirdparty.pparse.scan import ScanConfig, Scanner

    path = tmp_path / "fixture.engine"
    path.write_bytes(wrapped(modern_plan()))
    result = Scanner(ScanConfig(parsers=["tensorrt"])).scan(str(path))
    extraction = next(iter(result.extractions.values()))
    assert extraction.results()["tensorrt"].is_complete()
    assert len(extraction.children()) == 1
    child, = extraction.children()
    assert any(record["path"].endswith(f"/fixture.engine/{child.name()}")
               for record in result.report if "path" in record)
    assert INFO.container is not None
    assert INFO.default_load.depth == 0

    parser = ArgumentParser()
    parser.set_defaults(verbose=0, log_level=[])
    register_pparse_tensorrt(parser.add_subparsers())
    args = parser.parse_args(["tensorrt", "view", "--print", str(path)])
    args.func(args)
    output = capsys.readouterr().out
    assert "10.13.3.9" in output and "NAEL" in output


def test_parser_reads_only_envelope(monkeypatch):
    body = b"W" * 2_000_000
    raw = ftrt([(b"NGNE", ptrt(0xEF, body + b"\x8f\x8b\x8d\x8b")), (b"THGW", body)])
    ex = bytes_extraction(raw)
    original = ex.data().peek
    reads = []

    def peek(cursor, size):
        reads.append(size)
        return original(cursor, size)

    monkeypatch.setattr(ex.data(), "peek", peek)
    root = load(ex)
    assert max(reads) <= 32
    assert root.value["coverage"]["opaque"] == 2 * len(body)


def test_xml_roundtrip_and_resume(tmp_path):
    raw = wrapped(modern_plan())
    full = bytes_extraction(raw, "fixture.engine")
    expected = load(full).value
    assert audit(full).ok
    restored = pparse.load_xml(pparse.save_xml_string(full, fidelity="resume").encode())
    assert restored.results()["tensorrt"].value == expected
    assert [child.name() for child in restored.children()] == [child.name() for child in full.children()]

    path = tmp_path / "truncated.engine"
    cut = 4 + struct.unpack_from("<i", raw)[0] + 32 + 25
    path.write_bytes(raw[:cut])
    data = pparse.FileData(path=str(path))
    ex = pparse.BytesExtraction(name="truncated.engine", reader=pparse.Range(data.open(), data.length))
    root = configure_pparser()(ex).new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    xml = pparse.save_xml_string(ex, fidelity="resume")
    path.write_bytes(raw)
    resumed = pparse.load_xml(xml.encode(), allow_append=True)
    resumed.results()["tensorrt"].load()
    assert resumed.results()["tensorrt"].value == expected


@pytest.mark.parametrize("revision", [0xEF, 0xF0])
def test_opt_in_payload_tensors_and_fatbinary(revision, tmp_path):
    from thirdparty.pparse.view.tensorrt import TensorRTPayload
    from fixtures_tensorrt import payload_plan, tagged_fatbin

    raw = wrapped(payload_plan(revision, prefix=b"-" * 65_100))
    assert "payload" not in view(raw).root_node().value["sections"][0]
    path = tmp_path / "payload.engine"
    path.write_bytes(raw)
    obj = TensorRTPayload(tolerant=False).open_fpath(str(path))
    data = obj.root_node().value["sections"][0]["payload"].value
    assert [(t["name"], t["type"], t["shape"], t["elem_count"]) for t in data["tensors"]] == [
        ("images", "F32", [1, 3, 4, 4], 48), ("scores", "F16", [None, 16], None)
    ]
    assert data["tensors"][1]["dimensions_raw"] == [-9, 16]
    assert data["mapped_weight_bytes"] == 0
    assert data["recovered_graph_edges"] == 0
    assert data["coverage"]["embedded"] == len(tagged_fatbin()) - 4
    assert sum(data["coverage"].values()) == data["length"]
    child, = obj._extraction.children()
    assert child.open().peek(1000) == tagged_fatbin()[4:]
    assert audit(obj._extraction).ok
    xml = pparse.save_xml_string(obj._extraction, fidelity="resume")
    restored = pparse.load_xml(xml.encode())
    assert restored.results()["tensorrt"].value["sections"][0]["payload"].value == data


@pytest.mark.parametrize("count", [1, 3, 1 << 48])
def test_payload_invalid_tensor_count_keeps_fatbinary(count):
    from thirdparty.pparse.view.tensorrt import TensorRTPayload
    from fixtures_tensorrt import payload_plan

    obj = TensorRTPayload(tolerant=False).from_bytesio(io.BytesIO(payload_plan(count=count)))
    data = obj.root_node().value["sections"][0]["payload"].value
    assert not data["tensors"]
    assert len(data["fatbinaries"]) == 1


def test_payload_resume_preserves_bounded_children():
    from fixtures_tensorrt import payload_plan

    raw = wrapped(payload_plan(prefix=b"-" * 90_000, suffix=b"-" * 90_000))
    cut = 85_000
    buffer, part = growing_extraction(raw, cut, "payload.plan")
    root = configure_pparser(inspect_payload=True)(part).new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    buffer.seek(0, io.SEEK_END)
    buffer.write(raw[cut:])
    root.load()
    root.load()
    assert len(part.children()) == 1
    assert root.value["sections"][0]["payload"].value["located_tensor_count"] == 2
