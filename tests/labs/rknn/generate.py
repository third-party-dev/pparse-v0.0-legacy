"""Build the original synthetic RKNN fixtures with flatc. Run from this directory."""

import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as tmp:
    for fixture in ("tiny", "shared"):
        subprocess.run(
            ["flatc", "-o", tmp, "-b", "../../../src/thirdparty/pparse/data/fbs/rknn/schema.fbs", fixture + ".json"],
            check=True,
        )
        body = (Path(tmp) / (fixture + ".bin")).read_bytes()
        trailer = b'{"version":"example","nodes":[{"op":"RKNN_OP_NNBG"}]}'
        header = struct.pack("<8sQQ40x", b"RKNN", 6, len(body))
        Path("../../data/rknn", fixture + ".rknn").write_bytes(
            header + body + struct.pack("<Q", len(trailer)) + trailer
        )
