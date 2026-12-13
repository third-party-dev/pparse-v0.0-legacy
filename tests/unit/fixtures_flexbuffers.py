"""A stdlib FlexBuffers writer for tests, and the nine vectors of FORMAT-flexbuffers.md.

``encode(value)`` writes leaves first with a work list (no recursion), the way the
C++ builder does: values are aligned to their width and map keys are sorted and
pooled. Wrappers force the other types and knobs.
"""

from __future__ import annotations

import struct
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

VECTORS = {
    "int13": (13, "0d0401"),
    "f32": (0.5, "0000003f0e04"),
    "dbl": (0.1, "9a9999999999b93f0f08"),
    "blob": (b"\x01\x02\x03", "03010203036401"),
    "vec": ([1, 2, 3], "03010203040404062801"),
    "big": ([1, 70000], "0200000001000000701101000606" "0a2a01"),
    "mixed": (
        [1, "hi", 2.5, True, None],
        "02686900050000000100000" "00b00000000002040010000000000000006140e6a02192a01",
    ),
    "map": (
        {"a": 1, "b": [1, 2, 3], "s": "hi"},
        "610062000301020304040473000268690003121109030103011" "40c0428140624" "01",
    ),
    "maps": ([{"k": 1}, {"k": 2}], "6b000103010101010401" "0a010101020402" "0a042424042801"),
}


def vector_bytes(name: str) -> bytes:
    return bytes.fromhex(VECTORS[name][1])


class Typed(NamedTuple):
    """A typed vector of scalars (``kind`` int, uint, float or bool); ``fixed`` omits the size."""

    kind: str
    values: list
    fixed: bool = False
    width: Optional[int] = None


class Indirect(NamedTuple):
    kind: str
    value: Any
    width: Optional[int] = None


class Keys(NamedTuple):
    """A vector of keys (type 14, or 15)."""

    names: list
    code: int = 14


class Key(NamedTuple):
    name: Any


class Wide(NamedTuple):
    """``value`` (a list, dict, str or bytes) written with at least this width."""

    value: Any
    width: int


class UInt(NamedTuple):
    value: int


class Pairs(NamedTuple):
    """A map with entries as given (repeated keys allowed), keys of text or bytes."""

    items: list
    keys_count: Optional[int] = None


_SCALAR = {"int": 1, "uint": 2, "float": 3, "bool": 26}
_FMT = {"int": "bhiq", "uint": "BHIQ", "float": "??fd", "bool": "BHIQ"}


def _fit(kind: str, value: Any, least: int = 1) -> int:
    if kind == "float":
        if least <= 4 and (value != value or struct.unpack("<f", struct.pack("<f", value))[0] == value):
            return 4
        return 8
    for width in (1, 2, 4, 8):
        if width < least:
            continue
        low, high = (-(1 << (8 * width - 1)), 1 << (8 * width - 1)) if kind == "int" else (0, 1 << (8 * width))
        if low <= int(value) < high:
            return width
    return 8


def _raw(kind: str, value: Any, width: int) -> bytes:
    return struct.pack("<" + _FMT[kind]["1248".index(str(width))], value)


def _code(width: int) -> int:
    return (1, 2, 4, 8).index(width)


class _Item(NamedTuple):
    ftype: int
    value: Any  # inline value, or the target offset
    width: int  # inline: bytes the value needs; offset: width at the target


class Builder:
    def __init__(self, share_keys: bool = True, share_strings: bool = False) -> None:
        self.out = bytearray()
        self.share_keys = share_keys
        self.share_strings = share_strings
        self.keys: Dict[bytes, int] = {}
        self.strings: Dict[str, "_Item"] = {}


    def align(self, width: int) -> None:
        self.out += bytes(-len(self.out) % width)


    def key(self, name: Any) -> int:
        raw = name.encode() if isinstance(name, str) else name
        if self.share_keys and raw in self.keys:
            return self.keys[raw]
        at = self.keys[raw] = len(self.out)
        self.out += raw + b"\0"
        return at


    def leaf(self, value: Any) -> _Item:
        """Write one value that has no children."""
        if value is None:
            return _Item(0, 0, 1)
        if isinstance(value, bool):
            return _Item(26, value, 1)
        if isinstance(value, int):
            return _Item(1, value, _fit("int", value)) if value < 2**63 else _Item(2, value, 8)
        if isinstance(value, UInt):
            return _Item(2, value.value, _fit("uint", value.value))
        if isinstance(value, float):
            return _Item(3, value, _fit("float", value))
        least = 1
        if isinstance(value, Wide):
            value, least = value
        if isinstance(value, Key):
            return _Item(4, self.key(value.name), 1)
        if isinstance(value, (str, bytes)):
            if self.share_strings and isinstance(value, str) and value in self.strings:
                return self.strings[value]
            data = value.encode() if isinstance(value, str) else value
            width = max(least, _fit("uint", len(data)))
            self.align(width)
            self.out += _raw("uint", len(data), width)
            at = len(self.out)
            self.out += data + (b"\0" if isinstance(value, str) else b"")
            item = _Item(5 if isinstance(value, str) else 25, at, width)
            if isinstance(value, str):
                self.strings[value] = item
            return item
        if isinstance(value, Indirect):
            width = value.width or _fit(value.kind, value.value)
            self.align(width)
            at = len(self.out)
            self.out += _raw(value.kind, value.value, width)
            return _Item(_SCALAR[value.kind] + 5, at, width)
        if isinstance(value, Typed):
            kind, values = value.kind, value.values
            width = value.width or max([_fit(kind, v) for v in values] + [1 if value.fixed else _fit("uint", len(values))])
            self.align(width)
            if not value.fixed:
                self.out += _raw("uint", len(values), width)
            at = len(self.out)
            for v in values:
                self.out += _raw(kind, v, width)
            element = _SCALAR[kind]
            if value.fixed:
                return _Item(16 + (len(values) - 2) * 3 + element - 1, at, width)
            return _Item(36 if kind == "bool" else element + 10, at, width)
        if isinstance(value, Keys):
            offsets = [self.key(name) for name in value.names]
            width, at = self.offsets(offsets, least)
            return _Item(value.code, at, width)
        raise TypeError(value)


    def offsets(self, targets: List[int], least: int = 1) -> Tuple[int, int]:
        """A size-prefixed array of offsets (a keys vector); returns ``(width, position)``."""
        width = max(least, _fit("uint", len(targets)))
        while True:
            start = len(self.out) + (-len(self.out) % width) + width
            if all(start + i * width - t < 1 << (8 * width) for i, t in enumerate(targets)):
                break
            width *= 2
        self.align(width)
        self.out += _raw("uint", len(targets), width)
        at = len(self.out)
        for target in targets:
            self.out += _raw("uint", len(self.out) - target, width)
        return width, at


    def container(self, items: List[_Item], keys: Optional[Tuple[int, int, int]], least: int = 1) -> _Item:
        """A vector, or with ``keys`` (position, width, count) a map."""
        count = len(items)
        width = max(least, _fit("uint", count), keys[1] if keys else 1)
        while True:
            start = len(self.out) + (-len(self.out) % width)
            first = start + (3 if keys else 1) * width
            fits = all(
                (first + i * width - it.value < 1 << (8 * width)) if it.ftype not in (0, 1, 2, 3, 26) else it.width <= width
                for i, it in enumerate(items)
            )
            if keys:
                fits = fits and start - keys[0] < 1 << (8 * width)
            if fits:
                break
            width *= 2
        self.align(width)
        if keys:
            self.out += _raw("uint", len(self.out) - keys[0], width)
            self.out += _raw("uint", keys[1], width)
        self.out += _raw("uint", count, width)
        at = len(self.out)
        for item in items:
            self.slot(item, width)
        for item in items:
            self.out.append(self.packed(item, width))
        return _Item(9 if keys else 10, at, width)


    def slot(self, item: _Item, width: int) -> None:
        if item.ftype in (0, 1, 2, 26):
            self.out += _raw({1: "int"}.get(item.ftype, "uint"), int(item.value), width)
        elif item.ftype == 3:
            self.out += _raw("float", item.value, width)
        else:
            self.out += _raw("uint", len(self.out) - item.value, width)


    def packed(self, item: _Item, width: int) -> int:
        inline = item.ftype in (0, 1, 2, 3, 26)
        return item.ftype << 2 | _code(width if inline else item.width)


    def finish(self, root: _Item) -> bytes:
        if root.ftype in (0, 1, 2, 3, 26):
            width = root.width
            self.align(width)
        else:
            width = 1
            while len(self.out) + (-len(self.out) % width) - root.value >= 1 << (8 * width):
                width *= 2
            self.align(width)
        self.slot(root, width)
        self.out.append(self.packed(root, width))
        self.out.append(width)
        return bytes(self.out)


class _AddKey(NamedTuple):
    name: Any


def encode(value: Any, share_keys: bool = True, share_strings: bool = False) -> bytes:
    """Encode ``value``. A list or dict object used twice is written once and shared.

    As the C++ builder: each map key is written just before its value, and a map's
    entries are sorted by key when it is closed (``Pairs`` stays as given).
    """
    builder = Builder(share_keys, share_strings)
    done: Dict[int, _Item] = {}
    results: List[Any] = []
    # (value, children already written)
    work: List[Tuple[Any, bool]] = [(value, False)]
    while work:
        item, ready = work.pop()
        if isinstance(item, _AddKey):
            results.append(builder.key(item.name))
            continue
        inner, least = (item.value, item.width) if isinstance(item, Wide) else (item, 1)
        if not isinstance(inner, (list, dict, Pairs)) or isinstance(inner, (Typed, Keys, Indirect, Key, UInt)):
            results.append(builder.leaf(item))
            continue
        if id(item) in done:
            results.append(done[id(item)])
            continue
        if isinstance(inner, dict):
            entries = list(inner.items())
        elif isinstance(inner, Pairs):
            entries = list(inner.items)
        else:
            entries = None
        if not ready:
            work.append((item, True))
            if entries is None:
                work.extend((child, False) for child in reversed(inner))
            else:
                for name, child in reversed(entries):
                    work.append((child, False))
                    work.append((_AddKey(name), False))
            continue
        count = len(inner) if entries is None else 2 * len(entries)
        parts = results[len(results) - count :]
        del results[len(results) - count :]
        keys = None
        if entries is not None:
            pairs = list(zip([name for name, _ in entries], parts[0::2], parts[1::2]))
            if isinstance(inner, dict):
                pairs.sort(key=lambda p: p[0].encode())
            targets = [target for _, target, _ in pairs]
            parts = [it for _, _, it in pairs]
            if isinstance(inner, Pairs) and inner.keys_count is not None:
                targets = targets[: inner.keys_count]
            width, at = builder.offsets(targets, least)
            keys = (at, width, len(targets))
        done[id(item)] = builder.container(parts, keys, least)
        results.append(done[id(item)])
    return builder.finish(results[0])


def raw_root(body: bytes, target: int, ftype: int, width: int = 1, root_width: int = 1) -> bytes:
    """``body`` followed by a trailer whose offset points at ``target``."""
    offset = len(body) - target
    return body + offset.to_bytes(root_width, "little") + bytes([ftype << 2 | _code(width), root_width])
