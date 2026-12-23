"""Synthetic fatbinaries built independently of the parser."""

import struct

from fixtures_elf import elf

PTX = b".target sm_75\n.address_size 64\n"


def record(kind, payload, *, flags=0x11, encoded=0, decoded=0, extension=b"", version=0x101):
    stored = payload + bytes(-len(payload) % 8)
    return (
        struct.pack("<HHIQI8xI8xQ8xQ", kind, version, 64 + len(extension), len(stored), encoded, 75, flags, decoded)
        + extension
        + stored
    )


def bundle(*records):
    body = b"".join(records)
    return struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(body)) + body


def sample():
    cubin, _, _ = elf(machine=190, no_sections=True, override={"e_version": 124})
    return bundle(record(2, cubin), record(1, PTX + b"\0", extension=bytes(24)))
