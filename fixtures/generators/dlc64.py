"""The DLC of the fourth version with 64 bit lengths, as SNPE writes it: ``python3 dlc64.py DIRECTORY`` writes dlc/nr64.dlc from dlc/v4.dlc there.

Its model.params has the bytes of each weight in a ``Buffer`` of its own, whose vector has an offset and a length of 8 bytes. The flatbuffer is
written by hand: flatc 23.5.26 puts 4 bytes too many between the length and the data of some of them. A yolov8n that SNPE converted has the
bytes right after the length, for all of its 354 buffers."""

import io
import os
import struct
import sys
import zipfile

BUFFERS = [bytes(range(24)), bytes([1, 0, 0, 0, 2, 0, 0, 0])]  # w, conv_stride


def u32(b, at):
    return struct.unpack_from("<I", b, at)[0]


def without_bytes(params):
    """The same flatbuffer (ModelParameters) with the field ``bytes`` of each TensorData taken away: the slot of its vtable is made 0."""
    b = bytearray(params)

    def field(table, i):
        vtable = table - struct.unpack_from("<i", b, table)[0]
        at = vtable + 4 + 2 * i
        n = struct.unpack_from("<H", b, at)[0] if at < vtable + struct.unpack_from("<H", b, vtable)[0] else 0
        return (at, table + n) if n else (at, None)

    def each(table, i):
        _, at = field(table, i)
        if at is None:
            return []
        v = at + u32(b, at)
        return [p + u32(b, p) for p in range(v + 4, v + 4 + 4 * u32(b, v), 4)]

    slots = []
    for graph in each(u32(b, 0), 0):
        for tensor in each(graph, 1) + [t for n in each(graph, 2) for t in each(n, 0)]:
            slots.append(field(tensor, 1)[0])
    for at in slots:
        b[at : at + 2] = bytes(2)
    return bytes(b)


def params64(nested, buffers):
    """ModelParameters64 {buffers: [Buffer], params: [ubyte]}, Buffer {bytes: [ubyte] (vector64)}."""
    out = bytearray(struct.pack("<I4sHHHHHH", 20, b"NR64", 8, 12, 4, 8, 0, 0))  # the root is at 20, its vtable at 8
    out += struct.pack("<iII", 12, 0, 0)
    out[28:32] = struct.pack("<I", len(out) - 28)
    out += struct.pack("<I", len(nested)) + nested
    out += bytes(-len(out) % 4)
    out[24:28] = struct.pack("<I", len(out) - 24)
    at = len(out) + 4
    out += struct.pack("<I", len(buffers)) + bytes(4 * len(buffers))
    tables = []
    for i in range(len(buffers)):
        out += bytes(-(len(out) + 2) % 8) + struct.pack("<HHH", 6, 12, 4)  # the vtable, then the table at a multiple of 4
        while (len(out)) % 4:
            out += bytes(2)
        vtable = out.rfind(struct.pack("<HHH", 6, 12, 4))
        tables.append(len(out))
        out[at + 4 * i : at + 4 * i + 4] = struct.pack("<I", len(out) - at - 4 * i)
        out += struct.pack("<iQ", len(out) - vtable, 0)
    for table, data in reversed(list(zip(tables, buffers))):
        out += bytes(-len(out) % 8)
        out[table + 4 : table + 12] = struct.pack("<Q", len(out) - table - 4)
        out += struct.pack("<Q", len(data)) + data
    return bytes(out)


def archive(v4):
    out = io.BytesIO()
    with zipfile.ZipFile(v4) as z, zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as made:
        for name in z.namelist():
            data = z.read(name)
            if name == "model.params":
                data = data[:8] + params64(without_bytes(data[8:]), BUFFERS)
            made.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), data)
    return out.getvalue()


if __name__ == "__main__":
    folder = os.path.join(sys.argv[1], "dlc")
    data = archive(os.path.join(folder, "v4.dlc"))
    with open(os.path.join(folder, "nr64.dlc"), "wb") as f:
        f.write(data)
