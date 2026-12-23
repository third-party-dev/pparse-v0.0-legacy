"""The tagged object stream inside a raw ``ptrt`` revision-0 plan body, and the layers it holds. See FORMAT-tensorrt.md.

Grammar (E3, read from two public Ultralytics plans and checked against the source ONNX graph):

* ``T 01 00`` with ``T`` in 0x8002-0x8019 opens a typed scalar; the value follows (sizes in ``SCALARS``).
* ``18 80 01 00 n:u64`` is a string: an array of ``0x800c`` characters with the same count follows.
* ``01 80 E 01 00 n:u64`` is an array of ``n`` elements of type ``E``. Scalar elements follow raw. Object elements have no
  opening tag; each ends with the complement of ``E``. Array elements nest arrays the same way.
* ``T 01 00`` with any other ``T`` opens an object that ends with the 16-bit complement ``~T``. Some tags never get one: they
  are markers without a body, found when the complement of an enclosing object closes them.
* ``09 80 01 00 n:u64`` followed by bytes that are not a token is ``n`` raw bytes (the weight and kernel blob).
"""

from __future__ import annotations

import struct
from typing import Any, Callable, Dict, List, Optional, Tuple

ARRAY = 0x8001
STRING = 0x8018
CHARS = 0x800C
LENGTH = 0x8009
U64 = 0x8008
I32 = 0x8007
SCALARS = {
    0x8002: ("u8", "<B"), 0x8003: ("i8", "<b"), 0x8006: ("u32", "<I"), 0x8007: ("i32", "<i"), 0x8008: ("u64", "<Q"),
    0x8009: ("i64", "<q"), 0x800A: ("bool", "<?"), 0x800B: ("f32", "<f"), 0x800C: ("char", "<B"), 0x8019: ("f64", "<d"),
}  # fmt: skip
GUESS_SIZES = (4, 8, 1, 2)  # raw element sizes tried for arrays of an unknown scalar type
KEEP_BYTES = 1 << 16  # arrays up to this many bytes keep their data
MAX_ITEMS = 1_000_000  # about 300 MB of tree; the largest sample has 40k
MAX_DEPTH = 4096
MAX_STRING = 1 << 20
_CHUNK = 1 << 20


class StreamError(Exception):
    """The stream holds bytes the grammar does not explain."""


class _Bytes:
    """Cached reads through ``read(offset, length)``; short reads mean the end of the data."""

    def __init__(self, read: Callable[[int, int], bytes], end: int) -> None:
        self._read, self.end = read, end
        self._base, self._data = 0, b""

    def get(self, offset: int, length: int) -> bytes:
        if offset < 0 or offset + length > self.end:
            raise StreamError(f"read of {length} bytes at {offset} leaves the stream")
        begin = offset - self._base
        if begin < 0 or begin + length > len(self._data):
            self._base, self._data = offset, self._read(offset, max(length, _CHUNK))
            begin = 0
            if len(self._data) < length:
                raise StreamError(f"short read at {offset}")
        return self._data[begin : begin + length]

    def u16(self, offset: int) -> int:
        return struct.unpack("<H", self.get(offset, 2))[0]

    def u64(self, offset: int) -> int:
        return struct.unpack("<Q", self.get(offset, 8))[0]


def _opens(data: _Bytes, at: int) -> bool:
    return at + 4 <= data.end and data.get(at + 1, 3) == b"\x80\x01\x00"


def _token(data: _Bytes, at: int) -> bool:
    """Something the walker can continue with: an open tag, an array, a close, or the end."""
    if at == data.end:
        return True
    if at + 2 > data.end:
        return False
    tag = data.u16(at)
    return tag == ARRAY or 0x7F00 <= tag <= 0x7FFF or _opens(data, at)


def walk(read: Callable[[int, int], bytes], start: int, end: int) -> Dict[str, Any]:
    """Parse ``[start, end)``. Returns ``{items, objects, markers, open, error}``; offsets are those ``read`` takes."""
    data = _Bytes(read, end)
    root: Dict[str, Any] = {"tag": None, "items": []}
    stack: List[Dict[str, Any]] = [root]
    counts = {"objects": 0, "items": 0}
    markers: Dict[int, int] = {}
    at = start
    error = None
    try:
        while at < end:
            counts["items"] += 1
            if counts["items"] > MAX_ITEMS or len(stack) > MAX_DEPTH:
                raise StreamError(f"more than {MAX_ITEMS} items or {MAX_DEPTH} levels")
            tag = data.u16(at)
            if tag == ARRAY:
                at = _array(data, at, stack)
            elif 0x7F00 <= tag <= 0x7FFF:
                at = _close(data, at, stack, markers, counts)
            elif _opens(data, at):
                at = _open(data, at, tag, stack)
            else:
                raise StreamError(f"no token at {at}: {data.get(at, min(8, end - at)).hex(' ')}")
    except StreamError as exc:
        error = {"offset": at, "reason": str(exc)}
    still_open = [entry["tag"] for entry in stack[1:]]
    return {"items": root["items"], "objects": counts["objects"], "markers": dict(sorted(markers.items())), "open": still_open,
            "end": at, "error": error}  # fmt: skip


def _array(data: _Bytes, at: int, stack: List[Dict[str, Any]]) -> int:
    element = data.u16(at + 2)
    if not 0x8000 <= element <= 0x80FF or data.get(at + 4, 2) != b"\x01\x00":
        raise StreamError(f"array at {at} without an element tag")
    count = data.u64(at + 6)
    body = at + 14
    entry: Dict[str, Any] = {"tag": "array", "element": element, "count": count, "offset": at}
    if element in SCALARS or (element != ARRAY and count and not _token(data, body)):
        size = struct.calcsize(SCALARS[element][1]) if element in SCALARS else _guess(data, body, count)
        if body + count * size > data.end:
            raise StreamError(f"array at {at} of {count} x {size} bytes leaves the stream")
        entry.update(size=size, data=data.get(body, count * size) if count * size <= KEEP_BYTES else None)
        if element not in SCALARS:
            entry["guessed"] = True
        stack[-1]["items"].append(entry)
        return body + count * size
    entry["items"] = []
    stack[-1]["items"].append(entry)
    if element != ARRAY and count:
        element_entry = {"tag": element, "offset": body, "items": [], "element_of": entry, "left": count - 1}
        entry["items"].append(element_entry)
        stack.append(element_entry)
    return body


def _guess(data: _Bytes, body: int, count: int) -> int:
    for size in GUESS_SIZES:
        if body + count * size <= data.end and _token(data, body + count * size):
            return size
    raise StreamError(f"array at {body - 14} of an unknown type whose elements fit no size")


def _close(data: _Bytes, at: int, stack: List[Dict[str, Any]], markers: Dict[int, int], counts: Dict[str, int]) -> int:
    want = ~data.u16(at) & 0xFFFF
    match = next((index for index in range(len(stack) - 1, 0, -1) if stack[index]["tag"] == want), None)
    if match is None:
        raise StreamError(f"close {data.u16(at):#06x} at {at} without an open {want:#06x}")
    while len(stack) - 1 > match:
        marker = stack.pop()
        markers[marker["tag"]] = markers.get(marker["tag"], 0) + 1
        items = marker.pop("items")
        marker["marker"] = True
        stack[-1]["items"].extend(items)
    done = stack.pop()
    done["end"] = at + 2
    counts["objects"] += 1
    if done.get("left"):
        parent = done["element_of"]
        following = {"tag": done["tag"], "offset": at + 2, "items": [], "element_of": parent, "left": done["left"] - 1}
        parent["items"].append(following)
        stack.append(following)
    done.pop("element_of", None)
    done.pop("left", None)
    return at + 2


def _open(data: _Bytes, at: int, tag: int, stack: List[Dict[str, Any]]) -> int:
    if tag in SCALARS:
        name, code = SCALARS[tag]
        size = struct.calcsize(code)
        value = struct.unpack(code, data.get(at + 4, size))[0]
        if (
            tag == LENGTH
            and 0 < value <= data.end - at - 12
            and not _token(data, at + 12)
            and _token(data, at + 12 + value)
        ):
            stack[-1]["items"].append({"tag": "blob", "offset": at + 12, "length": value})
            return at + 12 + value
        stack[-1]["items"].append({"tag": name, "value": value})
        return at + 4 + size
    if tag == STRING:
        length = data.u64(at + 4)
        text = at + 12
        if (
            length > MAX_STRING
            or data.u16(text) != ARRAY
            or data.u16(text + 2) != CHARS
            or data.u64(text + 6) != length
        ):
            raise StreamError(f"string at {at} without its characters")
        stack[-1]["items"].append(
            {"tag": "string", "value": data.get(text + 14, length).decode("utf-8", "replace"), "offset": at}
        )
        return text + 14 + length
    entry = {"tag": tag, "offset": at, "items": []}
    stack[-1]["items"].append(entry)
    stack.append(entry)
    return at + 4


# ----- layers -----
INT_LISTS = {I32: "i", LENGTH: "q"}  # 0x8011 holds i32 sizes (revision 0, 0xEF); 0x80ea holds i64 sizes (0xF0)
ORIGIN_PREFIX = "[ONNX Layer: "
ORIGIN_SEPARATOR = "\x1e"


def _ints(entry: Dict[str, Any]) -> Optional[List[int]]:
    """An object ``i32 n, array<i32 or i64>[n]``: the list, or None when the two counts disagree."""
    items = entry.get("items", [])
    if (
        len(items) != 2
        or items[0].get("tag") != "i32"
        or items[1].get("tag") != "array"
        or items[1].get("element") not in INT_LISTS
    ):
        return None
    if items[0]["value"] != items[1]["count"] or items[1].get("data") is None:
        return None
    return list(struct.unpack(f"<{items[1]['count']}{INT_LISTS[items[1]['element']]}", items[1]["data"]))


def origins(text: str) -> Optional[List[str]]:
    """ONNX node names from ``[ONNX Layer: a]\\x1e[ONNX Layer: b]``, or None when the text has another form."""
    if not text:
        return []
    parts = text.split(ORIGIN_SEPARATOR)
    if not all(part.startswith(ORIGIN_PREFIX) and part.endswith("]") for part in parts):
        return None
    return [part[len(ORIGIN_PREFIX) : -1] for part in parts]


def _tensor(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    items = entry.get("items", [])
    if not items or items[0].get("tag") != "string":
        return None
    lists = [_ints(item) for item in items[1:3] if isinstance(item.get("tag"), int)]
    if len(lists) != 2 or None in lists:
        return None
    return {
        "name": items[0]["value"],
        "ints_0": lists[0],
        "shape_raw": lists[1],
        "offset": entry["offset"],
        "end": entry.get("end"),
    }


def _layer(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """``u64 n, array<T>[n] inputs, u64 m, array<T>[m] outputs, string name, [string origin], ...`` with tensor elements."""
    items = entry.get("items", [])
    if len(items) < 5 or [item.get("tag") for item in items[:5]] != ["u64", "array", "u64", "array", "string"]:
        return None
    if items[0]["value"] != items[1]["count"] or items[2]["value"] != items[3]["count"] or "items" not in items[1]:
        return None
    if "items" not in items[3]:
        return None
    inputs = [_tensor(item) for item in items[1]["items"]]
    outputs = [_tensor(item) for item in items[3]["items"]]
    if None in inputs or None in outputs or items[1]["element"] != items[3]["element"]:
        return None
    layer = {"kind": entry["tag"], "name": items[4]["value"], "offset": entry["offset"], "end": entry.get("end"),
             "tensor_tag": items[1]["element"], "inputs": inputs, "outputs": outputs}  # fmt: skip
    if len(items) > 5 and items[5].get("tag") == "string":  # newer producers: where the layer came from
        layer["origin_raw"] = items[5]["value"]
        layer["origins"] = origins(items[5]["value"])
    return layer


def layers(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every layer record in stream order, found anywhere in the tree."""
    found: List[Dict[str, Any]] = []
    pending: List[Tuple[List[Dict[str, Any]], int]] = [(items, 0)]
    while pending:
        current, index = pending.pop()
        if index >= len(current):
            continue
        pending.append((current, index + 1))
        entry = current[index]
        layer = _layer(entry) if isinstance(entry.get("tag"), int) else None
        if layer is not None:
            found.append(layer)
        if "items" in entry:
            pending.append((entry["items"], 0))
    return found


def blobs(items: List[Dict[str, Any]]) -> List[Dict[str, int]]:
    found: List[Dict[str, int]] = []
    pending = [items]
    while pending:
        for entry in pending.pop():
            if entry.get("tag") == "blob":
                found.append({"offset": entry["offset"], "length": entry["length"]})
            if "items" in entry:
                pending.append(entry["items"])
    return sorted(found, key=lambda item: item["offset"])
