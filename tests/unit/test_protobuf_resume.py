"""lazy/protobuf: stopping for more data, and fields the descriptor does not have (TASK-18.11).

The every-byte resume in memory is in test_load_order.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import pytest

import thirdparty.pparse.lib as pparse
from load_harness import fixed_extraction, new_root
from pparse_fixtures import deep, quiet, unwrap
from test_load_order import CASES, ONNX_OPTIONS, _field, _varint

PROTOBUF = "thirdparty.pparse.lazy.protobuf"
ONNX = CASES["onnx"].doc


def _root(doc: bytes) -> pparse.Node:
    return new_root(fixed_extraction(doc, "m.onnx"), PROTOBUF, "onnx", ONNX_OPTIONS)


def _attempt(root: pparse.Node) -> str:
    try:
        root.load()
    except Exception as e:  # the kind of exception is what is being tested
        return type(e).__name__
    return "ok"


def _top_level_ends() -> set:
    """Where a cut leaves a whole message: protobuf has no end marker."""
    head = _field(1, 7)
    return {len(head), len(head + _field(2, b"pparse-test"))}


def test_a_truncated_file_only_asks_for_more_data() -> None:
    outcomes: List[Tuple[int, str]] = []
    with quiet():
        for cut in range(1, len(ONNX)):
            got = _attempt(_root(ONNX[:cut]))
            if got != ("ok" if cut in _top_level_ends() else "EndOfDataException"):
                outcomes.append((cut, got))
    assert outcomes == []


def test_resume_from_saved_state_at_every_byte(tmp_path: Path) -> None:
    path = tmp_path / "m.onnx"

    def parse() -> Tuple[Any, pparse.Node]:
        data = pparse.FileData(path=str(path))
        extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
        factory = pparse.default_registry().parser(PROTOBUF)
        return extraction, factory(**ONNX_OPTIONS)(extraction, "onnx").new_result_root()

    path.write_bytes(ONNX)
    with quiet():
        _extraction, full = parse()
        full.load()
        expected = deep(full)

    wrong: List[Tuple[int, str]] = []
    for cut in range(1, len(ONNX)):
        if cut in _top_level_ends():
            continue
        path.write_bytes(ONNX[:cut])
        with quiet():
            extraction, root = parse()
            first = _attempt(root)
            if first != "EndOfDataException":
                wrong.append((cut, f"first load: {first}"))
                continue
            state = pparse.save_xml_string(extraction, fidelity="resume")
            path.write_bytes(ONNX)
            resumed = pparse.load_xml(state.encode(), allow_append=True).results()["onnx"]
            second = _attempt(resumed)
            if second != "ok" or deep(resumed) != expected:
                wrong.append((cut, f"resumed: {second}"))
    assert not wrong, f"{len(wrong)} cut points go wrong: {wrong[:12]}"


# Field numbers ModelProto does not have, one per wire type.
UNKNOWN = [
    (_varint(100 << 3 | 0) + _varint(300), 100, 0, 2),
    (_varint(101 << 3 | 1) + bytes(8), 101, 1, 8),
    (_field(102, b"hidden"), 102, 2, 6),
    (_varint(103 << 3 | 5) + bytes(4), 103, 5, 4),
]


@pytest.mark.parametrize("raw,number,wire_type,length", UNKNOWN)
def test_an_unknown_field_is_recorded_and_stepped_over(raw: bytes, number: int, wire_type: int, length: int) -> None:
    doc = _field(1, 7) + raw + _field(2, b"after")
    with quiet():
        root = _root(doc)
        root.load()
        value = unwrap(root)
    offset = len(_field(1, 7) + raw) - length
    assert value["producer_name"] == "after"
    assert value["_unknown_fields"] == [
        {"number": number, "wire_type": wire_type, "offset": offset, "length": length}
    ]


@pytest.mark.parametrize("raw", [u[0] for u in UNKNOWN])
def test_a_cut_unknown_field_asks_for_more_data(raw: bytes) -> None:
    head = _field(1, 7)
    with quiet():
        for cut in range(1, len(raw)):
            assert _attempt(_root(head + raw[:cut])) == "EndOfDataException", cut


def test_om_resume_from_saved_state_at_every_byte(tmp_path: Path) -> None:
    """The om fixture embeds a protobuf model definition."""
    case = CASES["om"]
    path = tmp_path / case.name

    def parse() -> Tuple[Any, pparse.Node]:
        data = pparse.FileData(path=str(path))
        extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
        factory = pparse.default_registry().parser(case.module)
        return extraction, factory(**case.options)(extraction, case.key).new_result_root()

    path.write_bytes(case.doc)
    with quiet():
        _extraction, full = parse()
        full.load()
        expected = deep(full)

    wrong: List[Tuple[int, str]] = []
    for cut in range(1, len(case.doc)):
        path.write_bytes(case.doc[:cut])
        with quiet():
            extraction, root = parse()
            first = _attempt(root)
            if first != "EndOfDataException":
                wrong.append((cut, f"first load: {first}"))
                continue
            state = pparse.save_xml_string(extraction, fidelity="resume")
            path.write_bytes(case.doc)
            resumed = pparse.load_xml(state.encode(), allow_append=True).results()[case.key]
            second = _attempt(resumed)
            if second != "ok" or deep(resumed) != expected:
                wrong.append((cut, f"resumed: {second}"))
    assert not wrong, f"{len(wrong)} cut points go wrong: {wrong[:12]}"
