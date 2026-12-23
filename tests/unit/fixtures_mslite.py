"""MindSpore Lite files the flatc samples do not cover: no identifier, encrypted envelope, weight file."""

import struct

from fixtures_tflite import FB, i32, string, table, tables, u8, vec

MSW = struct.pack("<I", 0x12345678).ljust(4096, b"\0") + struct.pack("<3f", 1.0, 2.0, 3.0)


def _tensor(data=None):
    fields = {1: i32(43), 2: vec("i", [2])}
    if data:
        fields[6] = vec("bytes", data)
    return table(fields)


def _msl0():
    """An Add node (tag 21 of the 1.0.0 union). Without an identifier the vtable directly follows the root offset."""
    node = table({0: string("add"), 2: table({0: u8(21), 1: table({})}), 3: vec("I", [0, 1]), 4: vec("I", [2])})
    model = {
        3: vec("I", [0]), 4: vec("I", [2]), 6: tables([node]),
        7: tables([_tensor(), _tensor(struct.pack("<2f", 1.0, 2.0)), _tensor()]),
        1: string("MindSpore Lite 1.0.0"),
    }

    class NoIdentifier(FB):
        def build(self, root):
            self.buf = bytearray(4)
            position = self._write_table(root)
            self.buf[0:4] = struct.pack("<I", position)
            # The converter writes the version last: move the string there.
            vtable = position - struct.unpack_from("<i", self.buf, position)[0]
            field = position + struct.unpack_from("<H", self.buf, vtable + 6)[0]
            self._align(4)
            at = self._write(string("MindSpore Lite 1.0.0"))
            old = field + struct.unpack_from("<I", self.buf, field)[0]
            self.buf[old : old + 25] = bytes(25)
            struct.pack_into("<I", self.buf, field, at - field)
            return bytes(self.buf)

    return NoIdentifier().build(model)


MSL0 = _msl0()


def encrypted(sizes=(40,)):
    out = b""
    for size in sizes:
        block = struct.pack("<i", 12) + bytes(range(12)) + struct.pack("<i", size) + bytes((i * 37 + 11) % 256 for i in range(size))
        out += struct.pack("<I", 0x7F3A5ED8) + b"\xaa" * 16 + struct.pack("<i", len(block)) + block
    return out
