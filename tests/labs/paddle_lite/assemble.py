"""Assemble Paddle Lite .nb test files from flatc-built FlatBuffers (see generate.sh); layout from FORMAT-paddle.md P5."""

import struct
import sys
from pathlib import Path

here = Path(sys.argv[1])
opt = b"v2.99.0".ljust(16, b"\0")
topology = (here / "program.bin").read_bytes()


def head(meta_version):
    return struct.pack("<H", meta_version) + opt + struct.pack("<Q", len(topology)) + topology


params = [(here / f"param{i}.bin").read_bytes() for i in range(3)]
v2 = bytearray(head(2) + struct.pack("<HH", 0, 0) + struct.pack("<HHI", 6, len(params), 32))
for i, desc in enumerate(params):
    pad = b"\0" * (4 * i)  # fb_offset 4, 8, 12: the reader skips fb_offset - 4 bytes before the ParamDesc
    v2 += struct.pack("<II", 4 + len(pad) + len(desc), 4 + len(pad)) + pad + desc
(here / "tiny_v2.nb").write_bytes(bytes(v2))
(here / "tiny_v1.nb").write_bytes(head(1) + (here / "combined.bin").read_bytes())
