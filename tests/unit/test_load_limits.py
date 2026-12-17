"""Every parser under a ``RecursionControl`` that skips nodes (TASK-85).

A control may only leave out children the parse can do without. Parsers mark the others
as required (``NodeContext.queue(child, required=True)``), so whatever the limit:

- the load ends, without an error;
- no state loads a node itself (the suite runs with strict loads, see ``conftest.py``);
- loading what was skipped afterwards gives the tree an unlimited load gives.

A parser added to ``CASES`` in ``test_load_order.py`` is covered here automatically.
"""

from __future__ import annotations

import struct
import zlib
from typing import Any, Callable, Dict, Optional

import pytest
from load_harness import Trace, fixed_extraction, load_the_rest, new_root, nodes_of, snapshot, values
from pparse_fixtures import bytes_extraction, quiet
from test_load_order import CASES, HAS_REQUIRED_CHILDREN, Case

import thirdparty.pparse.lib as pparse

REAL = sorted(name for name in CASES if not name.startswith("script-"))

# In these every queued child is required, so a limit skips nothing at all.
SEQUENTIAL = ["json", "json-nested", "msgpack", "bson", "ubjson", "xml", "xml-nested", "pickle", "tar", "zip-stored", "zip-deflate", "pytorch"]

CONTROLS: Dict[str, Callable[[], pparse.RecursionControl]] = {
    "max0": lambda: pparse.RecursionControl(max_depth=0),
    "max1": lambda: pparse.RecursionControl(max_depth=1),
    "max2": lambda: pparse.RecursionControl(max_depth=2),
    "max3": lambda: pparse.RecursionControl(max_depth=3),
    "skip-all": lambda: pparse.RecursionControl(min_depth=1, callback=lambda node: True),
}


# Known gap (TASK-18.1, found in TASK-18.1.3): an HDF5 object with several hard links is held by the link
# that is read first, and a limit changes which that is. Here /target is linked from the root and from /many.
HELD_BY_LOAD_ORDER = {
    ("hdf5-dense", "max1"): "the link that holds a multiply linked HDF5 object depends on the order of loading",
}


def _root(case: Case) -> pparse.Node:
    return new_root(fixed_extraction(case.doc, case.name), case.module, case.key, case.options or {})


def _load(case: Case, control: Optional[pparse.RecursionControl]) -> pparse.Node:
    with quiet(), Trace():  # the step budget: a load that never ends fails here
        root = _root(case)
        assert root.load(recursion=control) is root
    return root


@pytest.mark.parametrize("control", sorted(CONTROLS))
@pytest.mark.parametrize("name", REAL)
def test_a_limited_load_ends_and_the_rest_loads_to_the_same_tree(name: str, control: str) -> None:
    if (name, control) in HELD_BY_LOAD_ORDER:
        pytest.xfail(HELD_BY_LOAD_ORDER[(name, control)])
    case = CASES[name]
    full = _load(case, None)
    limit = CONTROLS[control]()
    limited = _load(case, limit)
    assert limit.current_depth() == 0
    assert limited.is_complete()
    with quiet():
        load_the_rest(full)
        load_the_rest(limited)
    assert values(snapshot(limited)) == values(snapshot(full))


@pytest.mark.parametrize("control", sorted(CONTROLS))
@pytest.mark.parametrize("name", SEQUENTIAL)
def test_a_limit_skips_nothing_in_a_sequential_format(name: str, control: str) -> None:
    case = CASES[name]
    assert name in HAS_REQUIRED_CHILDREN
    assert snapshot(_load(case, CONTROLS[control]())) == snapshot(_load(case, None))


@pytest.mark.parametrize("name", ["onnx", "om", "flatbuffers", "tflite", "bzip2", "xz"])
def test_children_the_parse_can_do_without_are_still_skipped(name: str) -> None:
    """Their position does not depend on parsing them, so ``max_depth=0`` leaves them for later."""
    case = CASES[name]
    full = [node for node in nodes_of(_load(case, None)) if node.is_complete()]
    limited_root = _load(case, pparse.RecursionControl(max_depth=0))
    complete = [node for node in nodes_of(limited_root) if node.is_complete()]
    assert complete == [limited_root]
    assert len(full) > 1


def test_onnx_loads_one_more_level_per_depth() -> None:
    case = CASES["onnx"]
    counts = [
        sum(node.is_complete() for node in nodes_of(_load(case, pparse.RecursionControl(max_depth=depth))))
        for depth in range(4)
    ]
    assert counts == sorted(counts) and counts[0] == 1 and counts[0] < counts[1] < counts[3]


# ----- gzip: the root reads its first member -----


def _gzip_member(data: bytes, name: Optional[str] = None, bgzf: bool = False) -> bytes:
    compressor = zlib.compressobj(6, zlib.DEFLATED, -15)
    raw = compressor.compress(data) + compressor.flush()
    tail = struct.pack("<II", zlib.crc32(data) & 0xFFFFFFFF, len(data))
    if bgzf:
        bsize = 12 + 6 + len(raw) + 8 - 1
        head = b"\x1f\x8b\x08\x04" + struct.pack("<IBB", 0, 0, 0xFF) + struct.pack("<H", 6) + b"BC"
        return head + struct.pack("<HH", 2, bsize) + raw + tail
    head = b"\x1f\x8b\x08" + bytes([8 if name else 0]) + struct.pack("<IBB", 0, 0, 3)
    return head + (name.encode() + b"\0" if name else b"") + raw + tail


def _gzip(raw: bytes, control: Optional[pparse.RecursionControl]) -> Any:
    extraction = bytes_extraction(raw, "blob.gz")
    root = pparse.default_registry().parser("thirdparty.pparse.lazy.gzip")()(extraction, "gzip").new_result_root()
    root.load(recursion=control)
    return extraction, root


def test_gzip_takes_the_payload_name_from_the_first_member_under_max_depth_0() -> None:
    """Before TASK-85 the first member was skipped and the root read its starting value: no name."""
    raw = _gzip_member(b"payload " * 50, name="stored.bin")
    _extraction, root = _gzip(raw, pparse.RecursionControl(max_depth=0))
    assert root._value["payload_name"] == "stored.bin"
    assert root._value["members"][0].is_complete()
    assert _gzip(raw, None)[1]._value["payload_name"] == "stored.bin"


def test_checkpoints_work_after_a_load_under_a_limit() -> None:
    """Decoder checkpoints live on the derived data, not in a node queue: a limited load leaves them usable.

    The members after the first are loaded on demand; walking them afterwards registers
    each member start as a checkpoint, and a read near the end then restores from one.
    """
    parts = [bytes([65 + i]) * 60_000 for i in range(6)]
    raw = b"".join(_gzip_member(part, bgzf=True) for part in parts) + _gzip_member(b"", bgzf=True)
    text = b"".join(parts)
    extraction, root = _gzip(raw, pparse.RecursionControl(max_depth=0))
    assert root._value["bgzf"] is True
    payload = extraction.children()[0].data()
    assert payload.stats()["decoded"] == 0

    node = root._value["members"][0]
    while node is not None:
        node.value["next"].load()
        node = node.value["next"].value["member"]
    assert sorted(payload.index.members) == list(range(1, len(parts) + 1))
    at = len(text) - 1000
    assert payload._bytes_at(at, 1000) == text[at:]
    stats = payload.stats()
    assert stats["persistent_restores"] == 1 and stats["decoded"] <= 60_000 + 1000 and stats["walked"] == 0, stats
    assert extraction.children()[0].open().peek(len(text) + 1) == text
