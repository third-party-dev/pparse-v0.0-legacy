"""Plan 1 core pieces: synthetic nodes (§4.3), lengths (§6.4), digests (§5), plain values (R1)."""

from __future__ import annotations

import collections
import io
import os
from pathlib import Path

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib import constants
from thirdparty.pparse.lib.plain import check_options, iter_violations, key_label, register_plain_type, short_repr
from thirdparty.pparse.utils import ListType, TypedBytes, TypedTuple

from pparse_fixtures import bytes_extraction, parse_with


# ----- synthetic nodes / R2 -----


def test_synthetic_node() -> None:
    extraction = bytes_extraction(b"0123456789")
    reader = extraction.open()
    reader.seek(3)
    node = pparse.Node.synthetic(reader, {"v": 1}, length=2)

    assert node.is_synthetic() and node.ctx() is None
    assert (node.tell(), node.length(), node.has_length()) == (3, 2, True)
    assert node.value == {"v": 1}
    assert node.load() is node


def test_context_free_unloaded_node_raises() -> None:
    root = parse_with("thirdparty.pparse.lazy.json", bytes_extraction(b"[1]"), "json")
    root.clear_ctx()
    root.unload()
    with pytest.raises(NotImplementedError, match="no ancestor can re-parse it"):
        root.value


def test_length_unknown_for_cursor_nodes() -> None:
    cursor = bytes_extraction(b"abc").data().open(1)
    node = pparse.Node.synthetic(cursor, None)
    assert not node.has_length() and node.length() is None and node.tell() == 1
    node.set_length(2)
    assert node.length() == 2


def test_inline_buffer_max_default() -> None:
    assert constants.INLINE_BUFFER_MAX == 64 * 1024 == pparse.INLINE_BUFFER_MAX


# ----- readers -----


def test_reader_data_and_start() -> None:
    data = pparse.BytesIoData(io.BytesIO(b"abcdef"))
    cursor = data.open(2)
    rng = pparse.Range(cursor, 3)
    assert cursor.data() is data and rng.data() is data
    assert rng.start() == 2 and rng.dup().start() == 2


# ----- digests -----


def test_sample_offsets_deterministic() -> None:
    assert pparse.Data.sample_offsets(100, chunk=10, samples=16) == [(0, 100)]
    offs = pparse.Data.sample_offsets(10_000, chunk=10, samples=4)
    assert offs[0] == (0, 10) and offs[-1] == (9_990, 10) and len(offs) == 6
    assert offs == pparse.Data.sample_offsets(10_000, chunk=10, samples=4)


def test_digest_full_sampled_and_cache(tmp_path: Path) -> None:
    import hashlib

    blob = os.urandom(50_000)
    path = tmp_path / "f.bin"
    path.write_bytes(blob)
    data = pparse.FileData(path=str(path))

    assert data.digest("sha256", chunk=4096) == hashlib.sha256(blob).hexdigest()
    sampled = data.digest(chunk=1000, samples=4)
    assert sampled == pparse.BytesIoData(io.BytesIO(blob)).digest(chunk=1000, samples=4)
    assert data.digest(chunk=1000, samples=4) is data.digest(chunk=1000, samples=4)  # cached

    # A change inside a sampled window changes the sampled digest; full catches any change.
    window_off = pparse.Data.sample_offsets(len(blob), 1000, 4)[2][0]
    changed = bytearray(blob)
    changed[window_off] ^= 0xFF
    other = pparse.BytesIoData(io.BytesIO(bytes(changed)))
    assert other.digest(chunk=1000, samples=4) != sampled
    assert other.digest("sha256") != data.digest("sha256")

    # Prefix digests (data that has grown since export).
    grown = pparse.BytesIoData(io.BytesIO(blob + b"more"))
    assert grown.digest(chunk=1000, samples=4, length=len(blob)) == sampled

    with pytest.raises(ValueError):
        data.digest("md5")
    with pytest.raises(ValueError):
        data.digest(length=len(blob) + 1)


# ----- plain values (R1) -----


def test_iter_violations() -> None:
    root = parse_with("thirdparty.pparse.lazy.json", bytes_extraction(b"[1]"), "json")
    good = {
        "s": "x",
        "b": b"y",
        "t": (1, None, True, 1.5),
        "set": {1, 2},
        "od": collections.OrderedDict(a=[1]),
        "node": root,
        "unloaded": pparse.UNLOADED_VALUE,
        "buf": io.BytesIO(b"z"),
        "typed": TypedBytes(b"ab", ListType.UBYTE),
        (1, 2): "tuple key",
    }
    nodes = []
    assert list(iter_violations(good, on_node=lambda n, p: nodes.append(n))) == []
    assert nodes == [root]

    class Local(bytes):
        pass

    bad = {"obj": object(), "sub": Local(b"x"), "nested": [{"deep": object()}], object(): 1}
    found = sorted(path for path, _ in iter_violations(bad, "v"))
    assert len(found) == 4

    # A node may be a key (pickle has dicts keyed by objects); it is walked, and options still refuse it.
    nodes.clear()
    keyed = {root: 1, (root, 2): root}
    assert list(iter_violations(keyed, on_node=lambda n, p: nodes.append(n))) == []
    assert nodes == [root, root, root]
    assert len(list(iter_violations({root: 1}, allow_nodes=False))) == 1

    cyclic: list = []
    cyclic.append(cyclic)
    assert list(iter_violations(cyclic)) == []


def test_labels_never_print_a_whole_object() -> None:
    class Loud:
        def __repr__(self) -> str:
            raise AssertionError("repr of an object in a label")

    assert key_label("a") == "'a'" and key_label((1, 2)) == "(1, 2)" and key_label(Loud()) == "<Loud>"
    assert len(key_label("x" * 10_000)) < 100 and len(key_label(1 << 5000)) < 100
    assert "<Loud>" in key_label((Loud(), 1)) and "<Loud>" in short_repr({"a": [Loud()]})
    assert "<Loud>" in next(iter_violations({Loud(): 1}, "v"))[0]
    shared: list = [0]
    for _ in range(200):
        shared = [shared, shared]  # its repr has 2**200 parts
    assert len(short_repr(shared)) < 200


def test_check_options_is_stricter() -> None:
    check_options({"a": [1, "x"], "b": {"k": None}})
    for bad in ({"a": {1}}, {"a": io.BytesIO()}, {"a": pparse.UNLOADED_VALUE}):
        with pytest.raises(TypeError):
            check_options(bad)


def test_typed_plain_types() -> None:
    t = TypedTuple((1, 2), ListType.INT)
    assert t == (1, 2) and t._pparse_type == ListType.INT

    class LocalTuple(tuple):
        pass

    with pytest.raises(TypeError):
        register_plain_type(LocalTuple)
    with pytest.raises(TypeError):
        register_plain_type(object)
