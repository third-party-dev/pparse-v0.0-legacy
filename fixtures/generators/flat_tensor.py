"""An ExecuTorch data file (``.ptd``): ``python3 flat_tensor.py DIRECTORY`` writes executorch/data.ptd there. Two tensors, one with
its dimensions in another order, and data of a backend that is no tensor."""

import struct
import sys
from pathlib import Path

from fixtures_tflite import FB, i8, string, table, tables, u32, u64, vec


def flat(named, segments, data, base=None):
    """``named``: (key, segment, (scalar type, shape, order of the dimensions) or None). ``segments``: (offset, size)."""
    entries = []
    for key, index, layout in named:
        x = {0: string(key), 1: u32(index)}
        if layout is not None:
            type, shape, order = layout
            x[2] = table({0: i8(type), 1: vec("i", shape), 2: vec("bytes", bytes(order))})
        entries.append(table(x))
    b = FB().build({0: u32(1), 1: tables([table({0: u64(o), 1: u64(n)}) for o, n in segments]), 2: tables(entries)}, b"FT01")
    # The header comes after the identifier: the root moves by its length.
    head = 40
    base = (len(b) + head + 15) // 16 * 16 if base is None else base
    whole = struct.pack("<I", struct.unpack("<I", b[:4])[0] + head) + b[4:8] + b"FH01" + struct.pack("<IQQQQ", head, 48, len(b) - 8, base, len(data)) + b[8:]
    return whole.ljust(base, b"\0") + data


def example():
    data = struct.pack("<4f", 1, 2, 3, 4) + struct.pack("<6h", *range(6)) + bytes(4) + b"backend!"
    return flat([("fc.weight", 0, (6, [2, 2], [0, 1])), ("conv.weight", 1, (2, [2, 3], [1, 0])), ("blob", 2, None)], [(0, 16), (16, 12), (32, 8)], data)


if __name__ == "__main__":
    path = Path(sys.argv[1]) / "executorch" / "data.ptd"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(example())
