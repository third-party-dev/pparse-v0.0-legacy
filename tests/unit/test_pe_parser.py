import io
import struct
from argparse import ArgumentParser

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.cli.pparse_pe import register_pparse_pe
from thirdparty.pparse.lazy.pe import INFO, configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.pe import Pe

from fixtures_pe import BLOB, BSS_RVA, DATA, DATA_RVA, EDATA, EDATA_RVA, PE, image
from fixtures_tensorrt import ftrt
from load_harness import growing_extraction
from pparse_fixtures import bytes_extraction


def open_image(data):
    return Pe(tolerant=False).from_bytesio(io.BytesIO(data))


def identify(data, name="sample.bin"):
    return probe(ProbeInput(name, name, len(data), memoryview(data)))


@pytest.mark.parametrize("bits", [32, 64])
def test_sections_and_exports(bits):
    raw = image(bits)
    obj = open_image(raw)
    assert obj.complete
    match = identify(raw)
    assert match.rank == Rank.STRUCTURE
    assert ("PE32+" if bits == 64 else "PE32") in match.reason
    assert obj.metadata["image_name"] == "fixture.dll"
    assert obj.metadata["linker_version"] == [2, 46]
    assert obj.metadata["timestamp"] == 0x12345678
    assert obj.metadata["machine"] == ("x86-64" if bits == 64 else "x86")
    assert [section["name"] for section in obj.sections()] == [".data", ".edata", ".bss"]

    item = obj.export("__tvm_dev_mblob")
    assert item == obj.export("alias") == obj.export(10)
    assert item["file_offset"] == DATA + 4
    assert item["max_length"] == 0x18 - 4
    assert obj.export_reader("__tvm_dev_mblob", len(BLOB)).peek(1000) == BLOB
    assert obj.export_reader(10).peek(1000) == raw[DATA + 4 : DATA + 0x18]
    assert obj.export_reader(10, 0x18) is None
    assert obj.export_reader(10, -1) is None
    assert obj.export(11)["kind"] == "forwarder"
    assert obj.export("forwarded")["forwarder"] == "KERNEL32.Sleep"
    assert obj.export_reader("forwarded") is None
    assert obj.export(12) is None
    assert obj.export("zero_fill")["kind"] == "unmapped"
    assert obj.export_reader("zero_fill") is None
    assert obj.export(14)["names"] == []
    assert obj.export_reader(14).peek(1000) == raw[DATA + 16 : DATA + 0x18]

    assert obj.section_reader(".data").peek(1000) == raw[DATA:EDATA]
    assert obj.section_reader(".bss") is None
    assert obj.rva_reader(60, 4).peek(1000) == struct.pack("<I", PE)
    assert obj.rva_reader(DATA_RVA + 0x17, 2) is None
    assert obj.rva_reader(DATA_RVA + 0x18) is None
    assert obj.rva_reader(BSS_RVA) is None
    assert audit(obj._extraction).ok


def test_nonzero_slice_and_coverage():
    raw = image() + b"overlay"
    parent = bytes_extraction(b"before" + raw + b"neighbor")
    child = pparse.BytesExtraction.child_of(parent, "mod.dll", pparse.Range(parent.data().open(6), len(raw)))
    configure_pparser()(child).new_result_root().load()
    obj = Pe(extraction=child)
    assert obj.export_reader("alias", len(BLOB)).peek(100) == BLOB
    counts = obj.coverage()
    assert counts["total"] == len(raw) == counts["known"] + counts["opaque"]
    end = 0
    for region in obj.regions():
        assert region["offset"] == end
        end += region["length"]
    assert end == len(raw)
    assert tuple(obj.regions())[-1]["kind"] == "opaque"
    assert audit(parent).ok


def test_certificate_address_is_a_file_offset():
    raw = bytearray(image())
    raw += bytes(16)
    struct.pack_into("<II", raw, PE + 24 + 112 + 4 * 8, len(raw) - 16, 16)
    obj = open_image(raw)
    certificate = obj.root_node().value["directories"][4]
    assert certificate["address_kind"] == "file_offset"
    assert any(r["name"] == "certificate table" and r["length"] == 16 for r in obj.regions())


def test_probe_requires_referenced_pe_signature():
    raw = image()
    assert identify(raw[: PE + 5]).rank == Rank.MAGIC
    assert identify(raw[: PE + 1]) is None
    assert identify(raw[: PE + 1], "example.dll") is None
    assert identify(b"MZ" + bytes(200), "old.exe") is None
    assert identify(b"prefix" + raw) is None
    head = bytearray(raw[:64])
    struct.pack_into("<I", head, 60, 5000)
    sample = ProbeInput("d.bin", "d.bin", 6000, head, read_at=lambda at, n: raw[PE : PE + n] if at == 5000 else b"")
    assert probe(sample).rank == Rank.STRUCTURE


def test_no_false_positives_on_other_registered_fixtures():
    from test_load_order import CASES

    assert all(identify(case.doc, case.name) is None for case in CASES.values() if case.key != "pe")


@pytest.mark.parametrize("cut", [1, 60, 64, 127, 155, 170, 471, EDATA, EDATA + 44, EDATA + 0x7E, 895])
def test_truncate_and_resume(cut):
    raw = image()
    stream, source = growing_extraction(raw, cut, "sample.dll")
    root = configure_pparser()(source).new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    stream.seek(cut)
    stream.write(raw[cut:])
    root.load()
    assert root.value == open_image(raw).root_node().value


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_roundtrip(fidelity):
    obj = open_image(image())
    state = pparse.save_xml_string(obj._extraction, fidelity=fidelity)
    restored = pparse.load_xml(state.encode())
    assert pparse.save_xml_string(restored, fidelity=fidelity) == state
    assert restored.results()["pe"].value == obj.root_node().value
    assert audit(restored).ok


@pytest.mark.parametrize(
    ("offset", "fmt", "value"),
    [
        (60, "<I", 2),
        (PE + 6, "<H", 100),
        (PE + 20, "<H", 1),
        (PE + 24 + 108, "<I", 1 << 31),
        (PE + 24 + 60, "<I", 0x40),
        (PE + 24 + 240 + 40 + 20, "<I", DATA),
        (PE + 24 + 240 + 40 + 12, "<I", DATA_RVA),
        (EDATA + 20, "<I", 1 << 31),
        (EDATA + 24, "<I", 1 << 31),
        (EDATA + 28, "<I", 0),
        (EDATA + 28, "<I", EDATA_RVA + 4),
    ],
)
def test_impossible_ranges(offset, fmt, value):
    raw = bytearray(image())
    struct.pack_into(fmt, raw, offset, value)
    with pytest.raises(pparse.UnsupportedFormatException):
        open_image(raw)


def test_bad_forwarder_and_ordinal_have_diagnostics():
    raw = bytearray(image())
    raw[EDATA + 0x70 : EDATA + 0x80] = b"x" * 16
    struct.pack_into("<H", raw, EDATA + 0x4C, 0xFFFF)
    obj = open_image(raw)
    value = obj.root_node().value
    assert len(value["problems"]) == 2
    assert obj.export("__tvm_dev_mblob") is None
    assert obj.export("forwarded")["forwarder"] is None
    assert obj.export_reader("forwarded") is None


def test_bounded_member_does_not_read_next_member():
    raw = image()
    enclosing = bytes_extraction(raw + b"next member")
    child = pparse.BytesExtraction.child_of(enclosing, "short.dll", pparse.Range(enclosing.data().open(), len(raw) - 1))
    root = configure_pparser()(child).new_result_root()
    with pytest.raises(pparse.UnsupportedFormatException, match="extraction"):
        root.load()


def test_scanner_parses_tensorrt_nael_child(tmp_path):
    path = tmp_path / "mod.engine"
    path.write_bytes(ftrt([(b"NAEL", image())]))
    result = Scanner(ScanConfig(parsers=["tensorrt", "pe"])).scan(str(path))
    child = next(ex for ex in result.extractions.values() if "pe" in ex.results())
    assert child.source().name().endswith("mod.engine")
    assert Pe(extraction=child).export_reader(10, len(BLOB)).peek(100) == BLOB


def test_file_probe_scanner_and_cli(tmp_path, capsys):
    path = tmp_path / "mod.dll"
    path.write_bytes(image())
    result = Scanner(ScanConfig(parsers=["pe"])).scan(str(path))
    (ex,) = result.extractions.values()
    assert Pe(extraction=ex).export("alias")["ordinal"] == 10
    assert INFO.default_load.depth == 0

    parser = ArgumentParser()
    parser.set_defaults(verbose=0, log_level=[])
    register_pparse_pe(parser.add_subparsers())
    args = parser.parse_args(["pe", "view", "--print", str(path)])
    args.func(args)
    assert "__tvm_dev_mblob" in capsys.readouterr().out
