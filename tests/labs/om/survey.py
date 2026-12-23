"""survey.py FILE...: header fields and the partition table of OM files (no pparse import; run with python -I)."""

import os
import struct
import sys


def survey(path):
    data = open(path, "rb").read()
    size = len(data)
    name = os.path.basename(path)
    if data[:4] != b"IMOD":
        print(name, size, data[:4], struct.unpack_from("<8I", data, 0) if size >= 32 else "")
        return
    headsize, version = struct.unpack_from("<II", data, 4)
    length = struct.unpack_from("<I", data, 0x4C)[0]
    encrypt, checksum, modeltype, genmode = data[0x50:0x54]
    model = data[0x54:0x74].split(b"\0")[0].decode("utf-8", "replace")
    print(f"{name} size={size} headsize={headsize:#x} version={version:#x} length={length} encrypt={encrypt} modeltype={modeltype} name={model}")
    for width in (8, 4):
        count = struct.unpack_from("<I", data, headsize)[0]
        table = 4 + (width - 4) + count * 3 * width
        fmt = "<QQQ" if width == 8 else "<III"
        if count > 32 or headsize + table > size:
            continue
        entries = [struct.unpack_from(fmt, data, headsize + 4 + (width - 4) + i * 3 * width) for i in range(count)]
        base = headsize + table
        spans = sorted((offset, length) for _, offset, length in entries)
        tiles = spans and spans[0][0] == 0 and all(a[0] + a[1] == b[0] for a, b in zip(spans, spans[1:])) and base + spans[-1][0] + spans[-1][1] == size
        if all(kind < 32 for kind, _, _ in entries) and tiles:
            print(f"  table width={width} count={count} data base={base:#x}")
            for kind, offset, length in entries:
                print(f"    type {kind:2} offset {offset:#10x} size {length:10}  {data[base + offset : base + offset + 16].hex()}")
            return
    print("  no table width tiles the file")


if __name__ == "__main__":
    for item in sys.argv[1:]:
        survey(item)
