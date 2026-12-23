import struct
from argparse import ArgumentParser

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.cli.pparse_cuda_fatbin import register_pparse_cuda_fatbin
from thirdparty.pparse.lazy.cuda_fatbin import INFO, configure_pparser, probe
from thirdparty.pparse.lazy.tensorrt import INFO as TRT_INFO
from thirdparty.pparse.lazy.tensorrt import configure_pparser as tensorrt_parser
from thirdparty.pparse.lib.audit import audit
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.scan import ScanConfig, Scanner
from thirdparty.pparse.view.cuda_fatbin import CudaFatbin
from thirdparty.pparse.view.tensorrt import TensorRTPayload

from fixtures_cuda_fatbin import PTX, bundle, record, sample
from fixtures_elf import Section, elf
from fixtures_tensorrt import ftrt, payload_plan, pe_image
from load_harness import growing_extraction
from pparse_fixtures import bytes_extraction


def identify(data, name="sample.bin", size=None):
    return probe(ProbeInput(name, name, len(data) if size is None else size, data))


def parse(extraction):
    root = configure_pparser()(extraction).new_result_root()
    root.load()
    return root


def test_probe_versions_and_bounds():
    raw = sample()
    match = identify(raw)
    assert match.rank == Rank.STRUCTURE
    assert "v1" in match.reason
    assert identify(raw[:5]).rank == Rank.MAGIC
    assert identify(raw + b"outside").rank == Rank.MAGIC
    assert identify(raw[:32], size=len(raw)).rank == Rank.STRUCTURE
    assert identify(b"unknown", "FILE.FATBIN").rank == Rank.EXTENSION
    assert identify(b"prefix" + raw) is None
    assert identify(raw[:16] + bytes(len(raw) - 16)).rank == Rank.MAGIC


def test_no_false_positives_on_other_registered_fixtures():
    from test_load_order import CASES

    assert all(identify(case.doc, case.name) is None for case in CASES.values() if case.key != "cuda-fatbin")


def test_nonzero_slice_and_coverage(tmp_path):
    raw = sample()
    parent = bytes_extraction(b"prefix" + raw + b"suffix")
    child = pparse.BytesExtraction.child_of(parent, "test.fatbin", pparse.Range(parent.data().open(6), len(raw)))
    root = parse(child)
    first, second = child.children()
    assert first.open().peek(1000).startswith(b"\x7fELF")
    assert second.open().peek(1000) == PTX
    assert first.provenance().offset == 86
    assert not first.results() and not second.results()
    value = root.value
    assert value["entries"][1]["header_size"] == 88
    end = 0
    for region in value["regions"]:
        assert region["offset"] == end
        end += region["length"]
    assert end == len(raw)
    assert sum(n for k, n in value["coverage"].items() if k != "total") == len(raw)
    assert audit(parent).ok

    path = tmp_path / "test.fatbin"
    path.write_bytes(raw)
    obj = CudaFatbin(tolerant=False).open_fpath(str(path))
    ptx = next(region for region in obj.regions() if region["name"] == "ptx")
    assert obj.region_reader(ptx).peek(1000) == PTX


@pytest.mark.parametrize("fidelity", ["index", "values", "resume"])
def test_xml_and_children(fidelity):
    source = bytes_extraction(sample(), "fixture.fatbin")
    root = parse(source)
    xml = pparse.save_xml_string(source, fidelity=fidelity)
    imported = pparse.load_xml(xml.encode())
    assert pparse.save_xml_string(imported, fidelity=fidelity) == xml
    assert imported.results()["cuda-fatbin"].value == root.value
    assert len(imported.children()) == 2
    assert audit(imported).ok


@pytest.mark.parametrize("cut", [1, 15, 16, 31, 70, 143, 144, 147, 213, -1])
def test_truncate_then_resume(cut):
    raw = sample()
    cut %= len(raw)
    buf, extraction = growing_extraction(raw, cut, "fixture.fatbin")
    root = configure_pparser()(extraction).new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    buf.seek(cut)
    buf.write(raw[cut:])
    root.load()
    assert root.value == parse(bytes_extraction(raw)).value
    assert len(extraction.children()) == 2


@pytest.mark.parametrize(
    ("offset", "fmt", "value"),
    [
        (8, "<Q", (1 << 64) - 1),
        (20, "<I", 1 << 30),
        (20, "<I", 0),
        (24, "<Q", 0),
        (24, "<Q", 1 << 63),
    ],
)
def test_hostile_lengths(offset, fmt, value):
    raw = bytearray(sample())
    struct.pack_into(fmt, raw, offset, value)
    ex = bytes_extraction(bytes(raw))
    with pytest.raises(pparse.UnsupportedFormatException):
        parse(ex)
    assert not ex.children()


def test_malformed_entry_cannot_use_sibling_bytes():
    raw = sample()
    parent = bytes_extraction(raw + raw)
    source = pparse.BytesExtraction.child_of(parent, "short.fatbin", pparse.Range(parent.data().open(), len(raw) - 1))
    with pytest.raises(pparse.UnsupportedFormatException, match="length"):
        parse(source)


def test_compressed_and_unknown_images_are_unloaded():
    body = bundle(
        record(2, b"\x7fELF\0\0\0\0", flags=0x2011, encoded=8, decoded=1000),
        record(1, b"\x28\xb5\x2f\xfdabcd", flags=0x8011),
        record(3, b"bitcode!"),
        record(1, PTX + b"\0", encoded=1000),
        record(2, b"\x7fELFxxxx"),
        record(1, b"future!!", version=0x102),
    )
    ex = bytes_extraction(body)
    value = parse(ex).value
    assert len(value["entries"]) == 5
    regions = [r for r in value["regions"] if r["name"] in ("stored image", "unresolved entry stream")]
    assert len(regions) == 6
    assert all(r["kind"] == "opaque" for r in regions)
    assert value["coverage"]["embedded"] == 0
    assert not ex.children()


def test_elf_scanner_locates_only_full_bundles(tmp_path):
    raw = sample()
    host, _, _ = elf([Section(".nv_fatbin", 1, raw + raw + raw[:-1]), Section(".data", 1, raw)])
    path = tmp_path / "host.elf"
    path.write_bytes(host)
    (tmp_path / "other.elf").write_bytes(host)
    result = Scanner(ScanConfig(parsers=["elf", "cuda_fatbin"])).scan(str(tmp_path))
    parent = next(ex for ex in result.extractions.values() if ex.name().endswith("/host.elf"))
    assert len(parent.children()) == 2
    for child in parent.children():
        assert len(child.results()["cuda-fatbin"].value["entries"]) == 2
        assert child.open().peek(len(raw) + 1) == raw
        cubin, ptx = child.children()
        assert cubin.results()["elf"].value["header"]["e_machine"] == 190
        assert ptx.open().peek(100) == PTX
    assert audit(parent).ok
    matched_cubins = [key for key in result.extractions if key.endswith(".cubin")]
    assert sum("/host.elf/" in path for path in matched_cubins) == 2
    assert sum("/other.elf/" in path for path in matched_cubins) == 2


def test_tensorrt_nael_pe_section_limits(tmp_path):
    raw = sample()
    pe = bytearray(pe_image()[:512])
    # One full bundle fits the virtual section, with a second in PE file padding.
    struct.pack_into("<8sIIII", pe, 328, b".nv_fatb", len(raw), 4096, 2 * len(raw), 512)
    plan = tmp_path / "fixture.engine"
    plan.write_bytes(ftrt([(b"NAEL", pe + raw + raw)]))
    view = TensorRTPayload(tolerant=False).open_fpath(str(plan))
    ex = view._extraction
    assert view.complete
    (dll,) = ex.children()
    (child,) = dll.children()
    assert child.open().peek(len(raw) + 1) == raw
    assert parse(child).value["coverage"]["total"] == len(raw)
    listed = list(TRT_INFO.container.entries(ex))
    assert {e.path for e in listed} == {f"{ex.name()}/{dll.name()}", f"{ex.name()}/{dll.name()}/{child.name()}"}
    assert audit(ex).ok


def test_tensorrt_ngne_child_opens_as_fatbin():
    raw = sample()
    tagged = struct.pack(">I", len(raw)) + raw
    ex = bytes_extraction(payload_plan(suffix=tagged), "fixture.engine")
    tensorrt_parser(inspect_payload=True)(ex).new_result_root().load()
    child = next(child for child in ex.children() if child.open().peek(len(raw) + 1) == raw)
    assert identify(child.open().peek(len(raw))).rank == Rank.STRUCTURE
    assert len(parse(child).value["entries"]) == 2
    assert audit(ex).ok


def test_cli(tmp_path, capsys):
    path = tmp_path / "sample.fatbin"
    path.write_bytes(sample())
    parser = ArgumentParser()
    parser.set_defaults(verbose=0, log_level=[])
    register_pparse_cuda_fatbin(parser.add_subparsers())
    args = parser.parse_args(["cuda-fatbin", "view", "--print", str(path)])
    args.func(args)
    assert "stored_size" in capsys.readouterr().out
    assert INFO.container is not None
