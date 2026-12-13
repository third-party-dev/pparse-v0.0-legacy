from __future__ import annotations

import argparse
import io
import json
import struct
import sys
from pathlib import Path

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.cli.pparse_elf import elf_view
from thirdparty.pparse.lazy.elf import INFO, probe
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.elf import Elf

from fixtures_elf import BLOB, BLOB_NAME, Section, elf, sample, sectionless
from pparse_fixtures import bytes_extraction, deep, file_extraction, parse_with


MODULE = "thirdparty.pparse.lazy.elf"


def view(data):
    return Elf(tolerant=False).from_bytesio(io.BytesIO(data))


def _probe(data, name="x.so"):
    return probe(ProbeInput(path=name, name=name, head=data[:64], size=len(data)))


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("order", ["little", "big"])
def test_headers_symbols_metadata_and_lazy_ranges(bits, order):
    data, offsets, table = sample(bits=bits, order=order, oversized=3, extended=True, extended_index=True)
    match = _probe(data)
    assert match.rank == Rank.STRUCTURE
    order_name = "LE" if order == "little" else "BE"
    machine = "i386" if bits == 32 else "x86-64"
    assert match.reason == f"ELF{bits} {order_name} DYN {machine} v1"
    obj = view(data)
    assert obj.header["class"] == bits and obj.header["byteorder"] == order
    assert (obj.header["phnum"], obj.header["shnum"], obj.header["shstrndx"]) == (2, 13, 12)
    assert obj.header["e_shoff"] == table
    assert [item["p_type"] for item in obj.segments()] == [1, 3]
    assert [item["sh_offset"] for item in obj.sections()] == offsets
    contents = obj.root_node().value["sections"]
    assert not any(node.is_complete() for node in contents)
    assert all(node.ctx().index != 2 for node in contents)
    assert obj.section_reader(".bss") is None
    assert obj.section_reader(".rodata").peek(100) == b"!" + BLOB
    assert obj.section(".debug_info")["compression"] == {"type": 1, "size": 800, "alignment": 1}
    assert obj.symbol_reader(BLOB_NAME).peek(100) == BLOB
    symbol = obj.symbol(BLOB_NAME)
    assert (symbol["offset"], symbol["length"], symbol["shndx"]) == (offsets[1] + 1, len(BLOB), 1)
    assert (symbol["bind"], symbol["type"], symbol["visibility"]) == (1, 1, 0)
    assert [symbol["bind_name"] for symbol in obj.symbols()] == ["LOCAL", "GLOBAL", "GLOBAL", "LOCAL", "GLOBAL"]
    for name in ("undef", "abs", "common"):
        assert obj.symbol(name)["offset"] is None
        assert obj.symbol_reader(name) is None
    assert obj.metadata == {
        "machine": "i386" if bits == 32 else "x86-64",
        "type": "DYN",
        "os_abi": 0,
        "flags": 0,
        "soname": "producer.so",
        "needed": ["libc.so"],
        "runpath": "$ORIGIN",
        "build_id": "deadbe",
        "comment": ["fixture compiler", "fixture linker"],
        "interpreter": "/test/ld.so",
    }
    notes = [note for node in contents if node.ctx().kind == "notes" for note in node.value]
    assert [note["desc"] for note in notes] == [b"\xde\xad\xbe", b"a"]
    assert obj.problems() == []
    assert all(not node.is_complete() for node in contents if node.ctx().kind in ("bytes", "strtab"))
    ranges = list(obj.regions())
    stop = 0
    for region in ranges:
        assert region["offset"] == stop
        stop += region["length"]
    assert stop == len(data)
    for index in range(obj.header["shnum"]):
        slack = table + index * obj.header["e_shentsize"] + (64 if bits == 64 else 40)
        assert any(r["kind"] == "opaque" and r["offset"] <= slack < r["offset"] + r["length"] for r in ranges)
    counts = obj.coverage()
    assert counts["size"] == len(data)
    assert counts["located"] + counts["opaque"] == len(data)


def test_bad_probe_and_fixture_discrimination():
    from test_load_order import CASES

    assert INFO.partial_ok
    assert _probe(b"\x7fELF").rank == Rank.MAGIC
    assert _probe(elf(override={"e_version": 0})[0]).rank == Rank.MAGIC
    assert _probe(b"MZ") is None
    assert _probe(b"\x7fELF\0\1").rank == Rank.MAGIC
    with pytest.raises(pparse.UnsupportedFormatException):
        view(b"\x7fELF\0\1")
    for name, case in CASES.items():
        if name != "elf":
            assert _probe(case.doc, case.name) is None, name
    registry = pparse.default_registry()
    elf_sample = ProbeInput(path="d.so", name="d.so", head=sample()[0], size=len(sample()[0]))
    for module in registry.parsers():
        info = registry.info(module)
        if module != MODULE and info is not None and info.probe is not None:
            match = info.probe(elf_sample)
            assert match is None or match.rank < Rank.MAGIC, module


@pytest.mark.parametrize("ident_version,object_version", [(2, 1), (1, 2), (2, 2)])
def test_unknown_version_keeps_header_and_opaque_payload(ident_version, object_version):
    data = bytearray(sample()[0])
    data[6] = ident_version
    struct.pack_into("<I", data, 20, object_version)
    match = _probe(data)
    assert match.rank == Rank.MAGIC
    assert f"ident v{ident_version}" in match.reason
    if ident_version != object_version:
        assert f"header v{object_version}" in match.reason
    obj = view(data)
    assert obj.header["e_version"] == object_version
    assert obj.segments() == obj.sections() == []
    assert obj.problems()[0]["reason"] == "unsupported ELF version"
    assert obj.decoded_coverage() == {"size": len(data), "decoded": 16, "opaque": len(data) - 16}


def test_decoded_regions_keep_named_opaque_payloads_and_do_not_load():
    data, offsets, _ = sample(oversized=3)
    obj = view(data)
    contents = obj.root_node()._value["sections"]
    regions = list(obj.regions(decoded=True))
    count = obj.decoded_coverage()
    assert not any(node.is_complete() for node in contents)
    assert count["decoded"] < obj.coverage()["located"]
    assert count["size"] == len(data) == count["decoded"] + count["opaque"]
    assert all(region["evidence"] and region["length"] > 0 for region in regions)
    assert [r["offset"] + r["length"] for r in regions] == [r["offset"] for r in regions[1:]] + [len(data)]
    assert [(r["length"], r["kind"]) for r in regions if r["name"] == ".rodata"] == [(1 + len(BLOB), "opaque")]
    assert [(r["length"], r["kind"]) for r in regions if r["name"] == ".debug_info"] == [(4, "opaque")]
    assert any(r["offset"] == offsets[9] and r["length"] == 24 and r["kind"] == "located" for r in regions)
    assert obj.metadata["build_id"] == "deadbe"
    assert obj.decoded_coverage()["decoded"] > count["decoded"]


def test_sectionless_decoded_regions_take_precedence_inside_a_segment():
    data = sectionless()
    obj = view(data)
    regions = list(obj.regions(decoded=True))
    assert regions[0]["offset"] == 0
    assert [r["offset"] + r["length"] for r in regions] == [r["offset"] for r in regions[1:]] + [len(data)]
    assert any(r["name"] == "LOAD" and r["kind"] == "opaque" for r in regions)
    assert any(r["name"] == "symtab" and r["kind"] == "located" for r in regions)


@pytest.mark.parametrize("etype", [1, 2, 4])
def test_other_file_types_and_embedded_range(etype):
    data, offsets, _ = sample(etype=etype)
    source = bytes_extraction(b"prefix" + data + b"suffix")
    cursor = source.open()
    cursor.seek(6)
    parser = pparse.default_registry().parser(MODULE)().from_reader(pparse.Range(cursor, len(data)), parent=source)
    root = parser.new_result_root()
    root.load()
    obj = Elf(parser.source())
    assert (len(obj.segments()) == 0) == (etype == 1)
    assert obj.symbol(BLOB_NAME)["offset"] == offsets[1] + 1
    assert obj.symbol_reader(BLOB_NAME).tell() == 6 + offsets[1] + 1
    assert obj.symbol_reader(BLOB_NAME).peek(100) == BLOB
    assert obj.coverage()["size"] == len(data)


def test_large_extended_section_table():
    index = 0xFFFF
    symbol = struct.pack("<IBBHQQ", 1, 0x11, 0, 0xFFFF, 0, len(BLOB))
    symbols = bytes(24) + symbol
    sections = [
        *([Section("", 0)] * (index - 1)),
        Section(".rodata", 1, BLOB),
        Section(".strtab", 3, b"\0payload\0"),
        Section(".symtab", 2, symbols, link=index + 1, entsize=24),
        Section(".symtab_shndx", 18, struct.pack("<II", 0, index), link=index + 2, entsize=4),
    ]
    data, _, _ = elf(sections, extended=True, etype=1)
    obj = view(data)
    assert len(obj.sections()) == index + 5
    assert obj.sections()[-1]["name"] == ".shstrtab"
    assert obj.symbol("payload")["shndx"] == index
    assert obj.symbol_reader("payload").peek(100) == BLOB
    assert obj.problems() == []

    data, _, _ = elf(sections[:-1], extended=True, etype=1)
    obj = view(data)
    assert obj.symbol_reader("payload") is None
    assert obj.problems()[0]["reason"] == "missing extended section index"


@pytest.mark.parametrize("field,value", [("e_shnum", 0xFFFF), ("e_shoff", 2**63), ("e_shentsize", 1)])
def test_hostile_table_does_not_hide_valid_segments(field, value):
    data, _, _ = sample()
    fields = {"e_shnum": (60, "H"), "e_shoff": (40, "Q"), "e_shentsize": (58, "H")}
    offset, fmt = fields[field]
    damaged = bytearray(data)
    struct.pack_into("<" + fmt, damaged, offset, value)
    obj = view(damaged)
    assert len(obj.segments()) == 2
    assert obj.sections() == []
    assert obj.problems()[0]["offset"] >= 0


@pytest.mark.parametrize(
    "field,value,reason",
    [
        (0, 0xFFFFFFFF, "string offset"),
        (24, 2**64 - 1, "range"),
        (32, 2**64 - 1, "range"),
    ],
)
def test_hostile_section_header(field, value, reason):
    data, _, table = sample()
    damaged = bytearray(data)
    struct.pack_into("<I" if field == 0 else "<Q", damaged, table + 64 + field, value)
    obj = view(damaged)
    assert any(reason in item["reason"] for item in obj.problems())
    assert obj.section(".comment")["offset"] is not None


@pytest.mark.parametrize(
    "offset,fmt,value,reason",
    [
        (24, "Q", 0, "overlapping section"),
        (32, "Q", 119, "invalid entry size"),
        (40, "I", 0xFFFFFFFF, "invalid string table index"),
        (56, "Q", 0, "invalid entry size"),
    ],
)
def test_overlapping_or_invalid_symbol_table(offset, fmt, value, reason):
    data, positions, table = sample()
    damaged = bytearray(data)
    if reason == "overlapping section":
        value = positions[1]
    struct.pack_into("<" + fmt, damaged, table + 4 * 64 + offset, value)
    obj = view(damaged)
    assert any(reason in item["reason"] for item in obj.problems())
    assert obj.metadata["build_id"] == "deadbe"
    assert sum(region["length"] for region in obj.regions()) == len(data)


def test_dynamic_without_terminator():
    data, offsets, _ = sample()
    damaged = bytearray(data)
    struct.pack_into("<q", damaged, offsets[5] + 3 * 16, 24)
    obj = view(damaged)
    assert obj.metadata["soname"] == "producer.so"
    assert any(item["reason"] == "missing DT_NULL" for item in obj.problems())


@pytest.mark.parametrize("gnu", [False, True])
def test_sectionless(gnu):
    data = sectionless(gnu=gnu)
    obj = view(data)
    assert obj.sections() == []
    assert obj.symbol_reader(BLOB_NAME).peek(100) == BLOB
    assert obj.problems() == []
    assert obj.coverage()["located"] < len(data)  # the unreferenced section-name byte pool is opaque


@pytest.mark.parametrize("gnu", [False, True])
def test_hostile_hash(gnu):
    obj = view(sectionless(gnu=gnu, malformed=True))
    assert obj.symbol(BLOB_NAME) is None
    assert any(problem["what"] == ("DT_GNU_HASH" if gnu else "DT_HASH") for problem in obj.problems())


def test_resume_at_every_byte(tmp_path):
    path = tmp_path / "truncated.so"
    data = sample(bits=32, order="big", extended=True, extended_index=True)[0]
    expected = deep(parse_with(MODULE, bytes_extraction(data), "elf"))
    for cut in range(len(data)):
        path.write_bytes(data[:cut])
        extraction = file_extraction(path)
        root = pparse.default_registry().parser(MODULE)()(extraction).new_result_root()
        try:
            root.load()
        except pparse.EndOfDataException:
            pass
        checkpoint = pparse.save_xml_string(extraction, fidelity="resume")
        path.write_bytes(data)
        resumed = pparse.load_xml(checkpoint.encode(), allow_append=True).results()["elf"]
        resumed.load()
        assert deep(resumed) == expected, f"cut at {cut}"


def test_large_symbol_table():
    obj = view(sample(count=200_000)[0])
    symbols = list(obj.symbols())
    assert len(symbols) == 200_000
    assert symbols[-1]["name"] == BLOB_NAME


def test_cli_view(tmp_path, capsys):
    path = tmp_path / "m.so"
    path.write_bytes(sample()[0])
    args = argparse.Namespace(path=str(path), print=True, save_xml=None, breakpoint=False, verbose=0, log_level=[])
    elf_view(args)
    output = capsys.readouterr().out
    assert "ELF" in output or "x86-64" in output
    assert not {"elftools", "lief"} & set(sys.modules)


LAB = Path(__file__).resolve().parents[1] / "labs" / "elf" / "out"


@pytest.mark.parametrize(
    "filename", ["m64.so", "m64s.so", "m64.o", "m32.so", "m32.o", "m64z.so", "m64-gnu-nosh.so", "m64-sysv-nosh.so"]
)
def test_readelf_oracle(filename):
    path = LAB / filename
    oracle_path = path.with_suffix(path.suffix + ".oracle.json")
    if not oracle_path.exists():
        pytest.skip("generate ELF lab samples with tests/labs/elf/build.sh")
    expected = json.loads(oracle_path.read_text())
    obj = Elf(tolerant=False).open_fpath(str(path))
    fields = obj.header
    assert (fields["class"], fields["phnum"], fields["shnum"]) == tuple(expected["header"])
    assert [
        [item["p_offset"], item["p_vaddr"], item["p_filesz"], item["p_memsz"]] for item in obj.segments()
    ] == expected["segments"]
    assert [[item["name"], item["sh_addr"], item["sh_offset"], item["sh_size"]] for item in obj.sections()] == expected[
        "sections"
    ]
    for dynamic, key in [(True, "dynsym"), (False, "symtab")]:
        if key in expected["symbols"]:
            observed = list(obj.symbols(dynamic=dynamic))
            assert [
                [s["index"], s["value"], s["size"], s["type_name"], s["bind_name"], s["visibility_name"]]
                for s in observed
            ] == [record[:6] for record in expected["symbols"][key]]
            # readelf adds version suffixes to names and displays section names for unnamed STT_SECTION entries.
            assert [s["name"] for s in observed if s["type"] != 3] == [
                record[6].split("@", 1)[0] for record in expected["symbols"][key] if record[3] != "SECTION"
            ]
    for key, value in expected["metadata"].items():
        assert obj.metadata[key] == value
    contents = obj.root_node().value["sections"]
    assert [
        [note["name"], len(note["desc"])] for node in contents if node.ctx().kind == "notes" for note in node.value
    ] == expected["notes"]
    dynamic_entries = [entry for node in contents if node.ctx().kind == "dynamic" for entry in node.value]
    assert [{key: entry[key] for key in ref} for entry, ref in zip(dynamic_entries, expected["dynamic"])] == expected[
        "dynamic"
    ]
    assert len(dynamic_entries) == len(expected["dynamic"])
    assert obj.symbol_reader(BLOB_NAME).peek(100) == BLOB
    assert obj.problems() == []


def test_scanner_default_leaves_section_contents_unloaded(tmp_path):
    from thirdparty.pparse.scan import ScanConfig, Scanner

    path = tmp_path / "sample.so"
    path.write_bytes(sample()[0])
    result = Scanner(ScanConfig(parsers=["elf"])).scan(str(path))
    extraction = next(iter(result.extractions.values()))
    root = extraction.results()["elf"]
    assert root.value["section_headers"].is_complete()
    assert all(not node.is_loaded() for node in root.value["sections"])
    assert Elf(extraction).symbol_reader(BLOB_NAME).peek(100) == BLOB


def test_declared_window_cannot_read_into_enclosing_data():
    data, _, section_at = sample()
    damaged = bytearray(data)
    struct.pack_into("<Q", damaged, section_at + 64 + 24, len(data) + 1)
    enclosing = bytes_extraction(b"prefix" + damaged + BLOB * 10)
    cursor = enclosing.open()
    cursor.seek(6)
    parser = pparse.default_registry().parser(MODULE)().from_reader(pparse.Range(cursor, len(data)))
    parser.new_result_root().load()
    obj = Elf(parser.source())
    assert obj.section_reader(".rodata") is None
    assert obj.symbol_reader(BLOB_NAME) is None
    assert "outside the extraction" in obj.problems()[0]["reason"]


def test_oversized_dynamic_entry_slack_is_opaque():
    entry = struct.pack("<qQ", 0, 0) + b"slack!"
    data, offsets, _ = elf([Section(".strings", 3, b"\0"), Section(".dynamic", 6, entry, link=1, entsize=len(entry))])
    obj = view(data)
    assert any(
        region["kind"] == "opaque" and region["offset"] == offsets[2] + 16 and region["length"] >= 6
        for region in obj.regions()
    )
    assert obj.metadata["type"] == "DYN"


@pytest.mark.parametrize("data", [sample(bits=32)[0], sectionless()])
def test_declared_full_extent_can_resume_an_in_progress_state(tmp_path, data):
    path = tmp_path / "incomplete.elf"
    expected = deep(parse_with(MODULE, bytes_extraction(data), "elf"))
    for cut in range(64, len(data), 11):
        path.write_bytes(data[:cut])
        source = pparse.FileData(path=str(path))
        extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(source.open(), len(data)))
        root = pparse.default_registry().parser(MODULE)()(extraction).new_result_root()
        try:
            root.load()
        except pparse.EndOfDataException:
            pass
        checkpoint = pparse.save_xml_string(extraction, fidelity="resume")
        path.write_bytes(data)
        resumed = pparse.load_xml(checkpoint.encode(), allow_append=True).results()["elf"]
        resumed.load()
        assert deep(resumed) == expected, f"cut at {cut}"


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
@pytest.mark.parametrize("data", [sample(oversized=3)[0], sectionless()])
def test_view_of_imported_xml(data, fidelity):
    original = view(data)
    xml = pparse.save_xml_string(original.root_node().ctx().parser().source(), fidelity=fidelity)
    obj = Elf(pparse.load_xml(xml.encode()))
    assert obj.coverage() == original.coverage()
    assert obj.symbol_reader(BLOB_NAME).peek(100) == BLOB
    assert obj.metadata == original.metadata


def test_linked_tls_symbol_uses_its_initialization_template():
    base = 0x4000
    symbols = bytes(24) + struct.pack("<IBBHQQ", 1, 0x16, 0, 1, 1, 2)
    data, _, _ = elf(
        [
            Section(".tdata", 1, b"abc", flags=0x402, addr=base),
            Section(".dynstr", 3, b"\0counter\0"),
            Section(".dynsym", 11, symbols, link=2, entsize=24),
        ],
        segments=[lambda offsets, end: (7, offsets[1], base, base, 3, 5, 4, 1)],
    )
    assert view(data).symbol_reader("counter").peek(100) == b"bc"
