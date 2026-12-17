"""Parser consistency phase 1: shared building blocks (docs/plans/PLAN-consistency-phase1.md)."""

from __future__ import annotations

import argparse
import io
import json
import struct
from pathlib import Path
from typing import Any

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.registry import BUILTIN_PARSER_MODULES

from pparse_fixtures import bytes_extraction, flatbuffers_bytes, parse_with


def ctx_over(data: bytes, start: int = 0, length: Any = None) -> pparse.NodeContext:
    extraction = bytes_extraction(data)
    reader = extraction.open()
    if length is not None:
        reader = pparse.Range(extraction.data().open(start), length)
    else:
        reader.seek(start)
    return pparse.NodeContext(None, reader, None)  # type: ignore[arg-type]


# ----- §1 read helpers -----


def test_short_reads_do_not_move() -> None:
    ctx = ctx_over(b"\x01\x02\x03")
    for call in (lambda: ctx.read_exact(4), lambda: ctx.read_u32(), lambda: ctx.unpack("<HH"), lambda: ctx.read_u64()):
        with pytest.raises(pparse.EndOfDataException) as info:
            call()
        assert ctx.tell() == 0
    err = info.value
    assert (err.offset, err.needed, err.available) == (0, 8, 3)
    assert "Not enough data to parse u64 (need 8 bytes at offset 0, have 3)" == str(err)


def test_integer_widths_and_byte_order() -> None:
    blob = struct.pack("<BbHhIiQq", 0xFF, -1, 0xBEEF, -2, 0xDEADBEEF, -3, 2**63, -4) + b"\x12\x34"
    ctx = ctx_over(blob)
    assert [ctx.read_u8(), ctx.read_i8(), ctx.read_u16(), ctx.read_i16()] == [0xFF, -1, 0xBEEF, -2]
    assert [ctx.read_u32(), ctx.read_i32(), ctx.read_u64(), ctx.read_i64()] == [0xDEADBEEF, -3, 2**63, -4]
    assert ctx.peek_int("u16", ">") == 0x1234 and ctx.read_u16(">") == 0x1234
    with pytest.raises(ValueError):
        ctx.read_int("u16", "!")


def test_unpack_and_peek_unpack() -> None:
    ctx = ctx_over(struct.pack("<If", 7, 1.5))
    assert ctx.peek_unpack("<I") == (7,) and ctx.tell() == 0
    assert ctx.unpack("<If") == (7, 1.5) and ctx.tell() == 8


@pytest.mark.parametrize(
    "data,value,size",
    [(b"\x00", 0, 1), (b"\x7f", 127, 1), (b"\x96\x01", 150, 2), (b"\xff" * 9 + b"\x01", 2**64 - 1, 10)],
)
def test_varint(data: bytes, value: int, size: int) -> None:
    ctx = ctx_over(data + b"tail")
    assert ctx.peek_varint() == (value, size) and ctx.tell() == 0
    assert ctx.read_varint() == value and ctx.tell() == size


def test_varint_truncated_and_too_long() -> None:
    ctx = ctx_over(b"\x96")
    with pytest.raises(pparse.EndOfDataException):
        ctx.read_varint()
    assert ctx.tell() == 0
    with pytest.raises(pparse.UnsupportedFormatException):
        ctx_over(b"\x80" * 11).read_varint()


def test_read_until_and_cstring() -> None:
    ctx = ctx_over(b"line one\nname\x00rest")
    assert ctx.read_until(b"\n") == b"line one\n"
    assert ctx.read_cstring(encoding="ascii") == "name" and ctx.peek_exact(4) == b"rest"

    with pytest.raises(pparse.EndOfDataException):
        ctx_over(b"no newline").read_until(b"\n")
    with pytest.raises(pparse.UnsupportedFormatException):
        ctx_over(b"x" * 100 + b"\n").read_until(b"\n", max_len=10)
    # within a Range the scan stops at the range end (end-of-data: the range may be data-so-far)
    bounded = ctx_over(b"abc\ndef\n", start=0, length=3)
    with pytest.raises(pparse.EndOfDataException):
        bounded.read_until(b"\n")
    long_line = ctx_over(b"y" * 5000 + b"\n")
    assert len(long_line.read_until(b"\n", include=False)) == 5000


def test_peek_at_least() -> None:
    ctx = ctx_over(b"abc")
    assert ctx.peek_at_least(2, 100) == b"abc"
    with pytest.raises(pparse.EndOfDataException, match="need 4 characters"):
        raise ctx.not_enough(4, 3, "thing", unit="characters")
    with pytest.raises(pparse.EndOfDataException):
        ctx.peek_at_least(4, 100)


# ----- §2 new_node / §3 finish -----


def _json_parser() -> Any:
    from thirdparty.pparse.lazy.json import configure_pparser

    return configure_pparser()(bytes_extraction(b'{"a": [1]}'), "json")


def test_new_node_defaults_and_options() -> None:
    from thirdparty.pparse.lazy.json.node import NodeContext as JsonContext
    from thirdparty.pparse.lazy.json.state import JsonParsingStart

    parser = _json_parser()
    root = parser.make_root_node()
    root.ctx().skip(1)
    child = parser.new_node(root, value={}, state=JsonParsingStart, queue=True, _key_reg="k")
    assert type(child.ctx()) is JsonContext  # parser.CONTEXT_CLASS
    assert child.tell() == 1 and child._value == {}
    assert child.ctx().key() == "k" and isinstance(child.ctx().state(), JsonParsingStart)
    assert root.ctx()._descendants == [child]
    assert child.ctx().parent() is root

    sized = parser.new_node(root, length=3)
    assert sized.has_length() and sized.length() == 3

    with pytest.raises(TypeError, match="does not declare"):
        parser.new_node(root, not_a_field=1)
    with pytest.raises(Exception):
        parser.new_node(root, state="NoSuchState")
    with pytest.raises(ValueError):
        parser.new_node(None)


def test_finish_marks_length_and_advances_parent() -> None:
    parser = _json_parser()
    root = parser.make_root_node()
    child = parser.new_node(root)
    child.ctx().skip(4)
    child.ctx().finish(child)
    assert child.length() == 4 and root.ctx().tell() == 4

    root.ctx().finish(root)  # a root keeps its window
    assert root.length() == len(b'{"a": [1]}')


def test_no_private_end_container_or_node_constructions() -> None:
    import pathlib

    lazy = pathlib.Path(pparse.__file__).parent.parent / "lazy"
    for path in lazy.rglob("*.py"):
        text = path.read_text()
        assert "_end_container_node" not in text, path
        if path.name == "state.py":
            assert "pparse.Node(" not in text, path


# ----- §4 states and return contract -----


def test_every_parser_state_derives_from_pparse_state() -> None:
    from test_registry_options import OPTIONS

    registry = pparse.default_registry()
    for module in BUILTIN_PARSER_MODULES:
        parser = registry.parser(module)(**OPTIONS[module])(bytes_extraction(b""), "p")
        assert issubclass(parser._base_state_cls, pparse.State), module
        completes = [s for name, s in parser._all_states.items() if name.endswith("Complete")]
        assert completes and all(issubclass(s, pparse.CompleteState) for s in completes), module


def test_invalid_state_result_is_an_error() -> None:
    from thirdparty.pparse.lazy.json.state import JsonParsingState

    class Broken(JsonParsingState):
        def parse_data(self, node: pparse.Node) -> Any:
            return None

    parser = _json_parser()
    root = parser.make_root_node()
    root.ctx()._init_state(Broken)
    with pytest.raises(pparse.UnsupportedFormatException, match="Broken.parse_data returned None"):
        root.load()


# ----- §9 views and CLI -----


def test_view_records_errors(tmp_path: Path) -> None:
    from thirdparty.pparse.view.json import Json

    path = tmp_path / "t.json"
    path.write_bytes(b'{"a": [1, 2')
    view = Json().open_fpath(str(path))
    assert not view.complete and isinstance(view.errors[0], pparse.EndOfDataException)
    assert view.root_node() is view._extraction.results()["json"]

    path.write_bytes(b"@@@")
    assert isinstance(Json().open_fpath(str(path)).errors[0], pparse.UnsupportedFormatException)
    with pytest.raises(pparse.UnsupportedFormatException):
        Json(tolerant=False).open_fpath(str(path))

    out = io.StringIO()
    Json().open_fpath(str(path)).print_errors(file=out)
    assert "Not a valid UTF-8 Encoded JSON" in out.getvalue()


def test_view_open_url_and_bytesio() -> None:
    from test_xmlio import _FakeSession
    from thirdparty.pparse.view.json import Json

    blob = json.dumps({"u": 1}).encode()
    view = Json().open_url("https://example.invalid/x.json", session=_FakeSession(blob))
    assert view.complete and view._extraction.name() == "https://example.invalid/x.json"
    assert Json().from_bytesio(io.BytesIO(blob))._extraction.name() == "unnamed.json"


def test_every_view_is_a_view_subclass() -> None:
    import importlib

    from thirdparty.pparse.cli.formats import VIEWS
    from thirdparty.pparse.view.base import View

    for fmt in VIEWS.values():
        for cmd in fmt.views:
            module, _, cls = cmd.view.partition(":")
            view_cls = getattr(importlib.import_module(module), cls)
            assert issubclass(view_cls, View) and view_cls.PARSER_MODULE in BUILTIN_PARSER_MODULES


def _cli(*registrars: Any) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pparse")
    parser.add_argument("--breakpoint", action="store_true")
    parser.add_argument("-v", "--verbose", action="count", default=0)
    parser.add_argument("--log-level", action="append", default=[])
    sub = parser.add_subparsers(dest="pparse_command", required=True)
    for register in registrars:
        register(sub)
    return parser


def test_all_format_clis_register_generated_views() -> None:
    import importlib

    from thirdparty.pparse.cli.formats import VIEWS

    modules = {
        "json": "pparse_json", "zip": "pparse_zip", "gzip": "pparse_gzip", "tar": "pparse_tar", "bzip2": "pparse_bzip2", "xz": "pparse_xz", "7z": "pparse_7z", "rar": "pparse_rar", "pickle": "pparse_pickle", "xml": "pparse_xml", "om": "pparse_om", "nnc": "pparse_nnc", "nnr": "pparse_nnr",
        "onnx": "pparse_onnx", "tflite": "pparse_tflite", "tosa": "pparse_tosa", "mnn": "pparse_mnn", "flatbuffers": "pparse_flatbuffers",
        "protobuf": "pparse_protobuf", "sentencepiece": "pparse_sentencepiece", "protobuf-text": "pparse_protobuf_text", "tfrecord": "pparse_tfrecord", "mlir": "pparse_mlir", "tf-table": "pparse_tf_table", "ocdbt": "pparse_ocdbt", "zarr": "pparse_zarr", "gguf": "pparse_gguf", "darknet": "pparse_darknet", "paddle": "pparse_paddle", "java-serialization": "pparse_java_serialization", "weka": "pparse_weka", "msgpack": "pparse_msgpack", "flexbuffers": "pparse_flexbuffers", "bson": "pparse_bson", "ubjson": "pparse_ubjson", "hdf5": "pparse_hdf5", "keras": "pparse_keras", "elf": "pparse_elf", "safetensors": "pparse_safetensors", "pytorch": "pparse_pytorch",
    }  # fmt: skip
    assert set(modules) == set(VIEWS)
    registrars = [getattr(importlib.import_module(f"thirdparty.pparse.cli.{m}"), "register_pparse_" + f.replace("-", "_")) for f, m in modules.items()]
    parser = _cli(*registrars)
    args = parser.parse_args(["pytorch", "view", "--force_traverse", "x.pt", "--save-xml", "s.xml"])
    assert args.force_traverse and args.save_xml == "s.xml" and callable(args.func)
    assert callable(parser.parse_args(["pytorch", "nn-calls", "x.pt"]).func)  # format-specific command kept


def test_generic_flatbuffers_view_works(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from pparse_fixtures import FLATBUFFERS_SCHEMA

    from thirdparty.pparse.cli import pparse_flatbuffers

    (tmp_path / "s.json").write_text(json.dumps(FLATBUFFERS_SCHEMA))
    (tmp_path / "t.bin").write_bytes(flatbuffers_bytes())
    args = _cli(pparse_flatbuffers.register_pparse_flatbuffers).parse_args(
        ["flatbuffers", "view", str(tmp_path / "s.json"), str(tmp_path / "t.bin")]
    )
    from thirdparty.pparse.cli.formats import run_view, view_command

    obj = run_view(view_command("flatbuffers"), args)
    assert obj.complete
    from pparse_fixtures import unwrap

    assert unwrap(obj.root_node())["root_table"] == {"x": 42, "s": "hi"}


# ----- §10 dead code -----


def test_legacy_scan_api_removed() -> None:
    assert not hasattr(pparse.Parser, "scan_data") and not hasattr(pparse.Extraction, "scan_data")
    parser = _json_parser()
    assert not hasattr(parser, "current")
    for module in BUILTIN_PARSER_MODULES:
        assert not hasattr(pparse.default_registry().parser(module)(), "scan_data"), module


def test_parse_with_still_works() -> None:
    root = parse_with("thirdparty.pparse.lazy.json", bytes_extraction(b"[1]"), "json")
    assert root.value.value == [1]


# ----- phase 2 §5: error path -----


def test_unexpected_raises_with_offset_and_excerpt() -> None:
    parser = _json_parser()
    root = parser.make_root_node()
    root.ctx().skip(3)
    with pytest.raises(pparse.UnsupportedFormatException) as info:
        pparse.unexpected("odd thing", root, b"\x00\x01" * 10)
    assert info.value.offset == 3
    assert str(info.value) == "odd thing (offset 3) [data: 00 01 00 01 00 01 00 01 00 01 00 01 00 01 00 01...]"


def test_debug_mode_breaks_first(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    hits = []
    monkeypatch.setattr(sys, "breakpointhook", lambda *a, **k: hits.append(1))
    pparse.set_debug(None)
    monkeypatch.setenv("PPARSE_DEBUG", "1")
    assert pparse.debug_enabled()
    with pytest.raises(pparse.UnsupportedFormatException):
        pparse.unexpected("x")
    assert hits == [1]

    pparse.set_debug(False)  # explicit setting wins over the environment
    with pytest.raises(pparse.UnsupportedFormatException):
        pparse.unexpected("x")
    assert hits == [1]


def test_no_breakpoint_calls_in_parsers() -> None:
    import pathlib
    import re

    root = pathlib.Path(pparse.__file__).parent.parent
    offenders = []
    for path in list((root / "lazy").rglob("*.py")) + list((root / "view").rglob("*.py")) + list((root / "lib").rglob("*.py")):
        for no, line in enumerate(path.read_text().splitlines(), 1):
            if re.match(r"\s*breakpoint\(\)", line) and path.name != "exceptions.py":
                offenders.append(f"{path.relative_to(root)}:{no}")
    assert offenders == []


@pytest.mark.parametrize(
    "module,data,match",
    [
        ("thirdparty.pparse.lazy.pickle", b"\x80\x04(\x91.", r"pickle opcode FROZENSET is not supported yet \(offset 4\)"),
        ("thirdparty.pparse.lazy.zip", b"XXXXXXXX", r"invalid zip record signature \(offset 4\) \[data: 58 58 58 58\]"),
        ("thirdparty.pparse.lazy.xml", b"\xff\xfe<\x00a\x00/\x00>\x00", "UTF-16LE XML is not supported yet"),
    ],
)
def test_unsupported_input_raises_instead_of_breaking(module: str, data: bytes, match: str) -> None:
    with pytest.raises(pparse.UnsupportedFormatException, match=match):
        parse_with(module, bytes_extraction(data), "p")
