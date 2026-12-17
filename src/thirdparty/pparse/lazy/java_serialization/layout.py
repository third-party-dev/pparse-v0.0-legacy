"""Java Object Serialization stream tokens and modified UTF-8."""

from __future__ import annotations

import struct

MAGIC = b"\xac\xed\x00\x05"
BASE_HANDLE = 0x7E0000
TOKEN = {
    0x70: "null", 0x71: "reference", 0x72: "descriptor", 0x73: "object",
    0x74: "string", 0x75: "array", 0x76: "class", 0x77: "block",
    0x78: "end_block", 0x79: "reset", 0x7A: "long_block",
    0x7B: "exception", 0x7C: "long_string", 0x7D: "proxy_descriptor", 0x7E: "enum",
}
PRIMITIVE = {
    "B": ">b", "C": ">H", "D": ">d", "F": ">f", "I": ">i",
    "J": ">q", "S": ">h", "Z": ">?",
}
WIDTH = {name: struct.calcsize(fmt) for name, fmt in PRIMITIVE.items()}
FIELDS = set(PRIMITIVE) | {"L", "["}
SERIALIZABLE = 0x02
CUSTOM = 0x01
EXTERNAL = 0x04
BLOCK_DATA = 0x08
ENUM = 0x10

COLLECTIONS = {
    "java.util.ArrayList": (8683452581122892189, (("I", "size"),), 4, 1),
    "java.util.Hashtable": (1421746759512286392, (("F", "loadFactor"), ("I", "threshold")), 8, 2),
    "java.util.HashMap": (362498820763181265, (("F", "loadFactor"), ("I", "threshold")), 8, 2),
}


def modified_utf8(raw: bytes) -> str:
    """Decode the UTF-16 code units encoded in a Java serialization string."""
    units = bytearray()
    at = 0
    while at < len(raw):
        first = raw[at]
        at += 1
        if 1 <= first <= 127:
            value = first
        elif 0xC0 <= first <= 0xDF and at < len(raw) and raw[at] & 0xC0 == 0x80:
            value = ((first & 31) << 6) | (raw[at] & 63)
            at += 1
            if 0 < value < 128:
                raise ValueError("noncanonical modified UTF-8 sequence")
        elif 0xE0 <= first <= 0xEF and at + 1 < len(raw) and all(b & 0xC0 == 0x80 for b in raw[at:at + 2]):
            value = ((first & 15) << 12) | ((raw[at] & 63) << 6) | (raw[at + 1] & 63)
            at += 2
            if value < 2048:
                raise ValueError("noncanonical modified UTF-8 sequence")
        else:
            raise ValueError("invalid modified UTF-8 sequence")
        units.extend(value.to_bytes(2, "big"))
    # The caller retains the raw bytes when UTF-16 contains unpaired units.
    return units.decode("utf-16be")


def structure(head: bytes) -> tuple[bool, str | None]:
    """Check a bounded early root and return its class name where available."""
    if len(head) < 5:
        return False, None
    token = TOKEN.get(head[4])
    if token == "null":
        return True, None
    if token in ("string", "long_string", "block", "long_block"):
        width = {"string": 2, "long_string": 8, "block": 1, "long_block": 4}[token]
        if len(head) < 5 + width:
            return False, None
        length = int.from_bytes(head[5:5 + width], "big")
        return length <= len(head) - 5 - width, None
    if token == "descriptor":
        offset = 5
    elif token in ("object", "array", "class", "enum") and head[5:6] == b"\x72":
        offset = 6
    else:
        return False, None
    size = int.from_bytes(head[offset:offset + 2], "big")
    end = offset + 2 + size
    if not size or end + 11 > len(head):
        return False, None
    try:
        name = modified_utf8(head[offset + 2:end])
    except ValueError:
        return False, None
    flags = head[end + 8]
    return flags < 0x20, name
