import io
import struct
from argparse import ArgumentParser

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.cli.pparse_macho import register_pparse_macho
from thirdparty.pparse.lazy.macho import configure_pparser, probe
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.macho import MachO

from fixtures_macho import BLOB, DATA, EXPORT_OFFSET, NAME, STRINGS_OFFSET, SYMBOL_OFFSET, VM, thin, trie, universal
from load_harness import growing_extraction
from pparse_fixtures import bytes_extraction


def open_image(data, strict=True):
    return MachO(tolerant=not strict).from_bytesio(io.BytesIO(data))


def identify(data, name="blob.bin"):
    return probe(ProbeInput(name, name, len(data), memoryview(data)))


@pytest.mark.parametrize("bits,order", [(32, "<"), (32, ">"), (64, "<"), (64, ">")])
def test_thin_sections_symbols_and_endianness(bits, order):
    data = thin(bits, order)
    obj = open_image(data)
    assert obj.complete
    assert identify(data).rank == Rank.STRUCTURE
    assert f"{bits}-bit" in identify(data).reason
    assert obj.section("__const", "__DATA")["address"] == VM + DATA
    assert obj.section_reader("__const").peek(100) == BLOB
    assert obj.section_reader("__bss") is None
    assert obj.symbol_reader("_zero_fill") is None
    assert obj.symbol_reader("_undefined") is None
    assert obj.symbol_reader(NAME).peek(100) == BLOB
    assert obj.symbol_reader(NAME, 8).peek(100) == BLOB[:8]
    assert obj.symbol_reader(NAME, 13) is None
    assert next(obj.symbols())["file_offset"] == DATA
    assert next(obj.exports())["file_offset"] == DATA
    assert next(r for r in obj.exports() if r["name"] == "forwarded")["kind"] == "reexport"
    assert audit(obj._extraction).ok


def test_trie_without_classic_symtab_and_empty_edge():
    # An empty edge can terminate an older linker's shared-prefix name.
    data = bytes((0, 1)) + b"blob\0\x08" + bytes((0, 1, 0, 12, 3, 0, 0x80, 4, 0))
    obj = open_image(thin(symtab=False, export_data=data))
    assert obj.symbol_reader("blob").peek(100) == BLOB
    assert not list(obj.symbols())


def test_symbol_and_export_disagreement_does_not_supply_range():
    data = thin(export_data=trie((NAME.encode(), bytes((0, 0x81, 4)))))
    obj = open_image(data)
    assert obj.symbol_reader(NAME) is None
    assert obj.section_reader("__const").peek(100) == BLOB


@pytest.mark.parametrize("bits", [32, 64])
def test_universal_slices_through_scanner(bits, tmp_path):
    data = universal(bits)
    path = tmp_path / "universal.dylib"
    path.write_bytes(data)
    match = identify(data)
    assert match.rank == Rank.STRUCTURE and f"fat{bits}" in match.reason
    result = Scanner(ScanConfig(parsers=["macho"])).scan(str(path))
    parent = next(iter(result.extractions.values()))
    obj = MachO(extraction=parent)
    assert len(result.extractions) == 3
    assert [arch["cpu_name"] for arch in obj.architectures()] == ["x86_64", "arm64"]
    assert obj.slice(1).symbol_reader(NAME).peek(100) == BLOB
    assert obj.slice(0).symbol_reader(NAME).peek(100) == BLOB
    assert obj.coverage()["embedded"] == 2 * len(thin())
    assert audit(parent).ok


def test_universal_unresolved_members_keep_bounded_regions():
    raw = bytearray(universal())
    struct.pack_into(">I", raw, 8 + 12, 28)
    obj = open_image(raw)
    assert obj.slice(0) is None
    assert obj.slice(1).symbol_reader(NAME).peek(100) == BLOB
    unresolved = next(r for r in obj.regions() if r["name"] == "unresolved universal member")
    assert unresolved["kind"] == "opaque"
    assert obj.region_reader(unresolved).peek(100) == raw[0x400:0x41C]


def test_unknown_export_terminal_preserves_its_bytes():
    encoded = b"\x20\x55"
    obj = open_image(thin(symtab=False, export_data=trie((b"unknown", encoded))))
    (entry,) = obj.exports()
    assert entry["kind"] == "unknown"
    assert obj.symbol_reader("unknown") is None
    region = next(r for r in obj.regions() if r["name"] == "unresolved export terminal")
    assert region["kind"] == "opaque"
    assert obj.region_reader(region).peek(100) == encoded


def test_extraction_relative_offsets_and_coverage():
    raw = thin()
    parent = bytes_extraction(b"prefix" + raw + b"neighbor")
    child = pparse.BytesExtraction.child_of(parent, "model.dylib", pparse.Range(parent.data().open(6), len(raw)))
    configure_pparser()(child).new_result_root().load()
    obj = MachO(extraction=child)
    assert obj.symbol(NAME)["file_offset"] == DATA
    assert obj.symbol_reader(NAME).start() == DATA + 6
    assert obj.symbol_reader(NAME).peek(100) == BLOB
    end = 0
    for region in obj.regions():
        assert region["offset"] == end
        end += region["length"]
    assert end == len(raw)
    assert obj.coverage()["opaque"] > 0
    assert sum(v for k, v in obj.coverage().items() if k != "total") == len(raw)
    assert audit(parent).ok


def test_probe_java_and_other_formats():
    from test_load_order import CASES

    java = b"\xca\xfe\xba\xbe\x00\x00\x00\x3d\x00\x0a" + bytes(100)
    assert identify(java, "java.class") is None
    assert identify(thin()[:4]).rank == Rank.MAGIC
    for key, case in CASES.items():
        if key != "macho":
            assert identify(case.doc, case.name) is None, key


@pytest.mark.parametrize(
    "cut", [1, 30, 35, 95, 236, EXPORT_OFFSET + 1, EXPORT_OFFSET + 37, STRINGS_OFFSET + 8, len(thin()) - 1]
)
def test_thin_truncate_and_resume(cut):
    raw = thin()
    stream, ex = growing_extraction(raw, cut, "sample.macho")
    root = configure_pparser()(ex).new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    stream.seek(cut)
    stream.write(raw[cut:])
    root.load()
    assert root.value == open_image(raw).root_node().value


def test_universal_truncate_and_resume():
    raw = universal()
    cut = 0x800
    stream, ex = growing_extraction(raw, cut, "sample.macho")
    root = configure_pparser()(ex).new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    assert len(ex.children()) == 1
    stream.seek(cut)
    stream.write(raw[cut:])
    root.load()
    assert len(ex.children()) == 2
    assert MachO(extraction=ex).slice(1).symbol_reader(NAME).peek(100) == BLOB


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
@pytest.mark.parametrize("data", [thin(), universal(64)], ids=["thin", "universal"])
def test_xml_roundtrip(fidelity, data):
    obj = open_image(data)
    state = pparse.save_xml_string(obj._extraction, fidelity=fidelity)
    imported = pparse.load_xml(state.encode())
    assert pparse.save_xml_string(imported, fidelity=fidelity) == state
    restored = MachO(extraction=imported)
    assert restored.root_node().value == obj.root_node().value
    if restored.architectures():
        restored = restored.slice(0)
    assert restored.symbol_reader(NAME).peek(100) == BLOB
    assert audit(imported).ok


@pytest.mark.parametrize(
    ("offset", "value"),
    [
        (16, 1 << 31),
        (36, 0),
        (36, 1 << 31),
        (36, 9),
        (96, 1 << 30),
        (152, 32),
        (32 + 72 + 160 + 12, 1 << 31),
        (32 + 72 + 160 + 16, SYMBOL_OFFSET),
    ],
)
def test_impossible_counts_and_ranges(offset, value):
    raw = bytearray(thin())
    struct.pack_into("<I", raw, offset, value)
    with pytest.raises(pparse.UnsupportedFormatException):
        open_image(raw)


@pytest.mark.parametrize(
    "payload",
    [
        b"\0\x01name\0\0",
        b"\0\x01name\0\x7f",
        b"\x80" * 10,
        b"\x06\0",
    ],
)
def test_invalid_trie_is_bounded(payload):
    obj = open_image(thin(export_data=payload), strict=False)
    assert isinstance(obj.errors[0], pparse.UnsupportedFormatException)
    assert obj.symbol_reader(NAME).peek(100) == BLOB


def test_invalid_nlist_string_and_section():
    data = bytearray(thin(export_data=b""))
    struct.pack_into("<I", data, SYMBOL_OFFSET, 1 << 31)
    data[SYMBOL_OFFSET + 16 + 5] = 255
    obj = open_image(data)
    assert obj.symbol_reader(NAME) is None
    assert obj.symbol_reader("_zero_fill") is None
    assert len(obj.root_node().value["problems"]) == 1


def test_slice_cannot_borrow_bytes():
    doc = thin()
    parent = bytes_extraction(doc + b"next member")
    member = pparse.BytesExtraction.child_of(parent, "short.macho", pparse.Range(parent.data().open(), DATA))
    root = configure_pparser()(member).new_result_root()
    with pytest.raises(pparse.UnsupportedFormatException, match="extraction"):
        root.load()


def test_bad_fat_entries():
    data = bytearray(universal())
    struct.pack_into(">I", data, 8 + 20 + 8, 0x400)
    assert identify(data) is None
    with pytest.raises(pparse.UnsupportedFormatException, match="overlapping"):
        open_image(data)


def test_cli(tmp_path, capsys):
    path = tmp_path / "sample.dylib"
    path.write_bytes(thin())
    parser = ArgumentParser()
    parser.set_defaults(verbose=0, log_level=[])
    register_pparse_macho(parser.add_subparsers())
    args = parser.parse_args(["macho", "view", "--print", str(path)])
    args.func(args)
    assert NAME in capsys.readouterr().out
