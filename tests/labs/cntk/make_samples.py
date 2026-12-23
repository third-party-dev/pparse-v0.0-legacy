"""Tiny CNTK models written from the layouts in FORMAT-cntk.md (CNTK itself no longer installs).

``python make_samples.py tests/data/cntk``; needs ``protoc`` for the v2 message.
"""

import struct
import subprocess
import sys
from pathlib import Path

here = Path(__file__).parent
proto = Path(__file__).parents[3] / "src/thirdparty/pparse/data/proto"
out = Path(sys.argv[1])


def wide(text):
    return (text + "\0").encode("utf-16-le")


def u64(number):
    return struct.pack("<Q", number)


nodes = wide("float") + wide("InputValue") + wide("x") + struct.pack("<II", 1, 2)
matrix = b"d" + wide("BMAT") + u64(4) + wide("unnamed") + struct.pack("<i", 0) + u64(2) + u64(2)
matrix += struct.pack("<4f", 1, 2, 3, 4) + wide("EMAT")
nodes += wide("float") + wide("LearnableParameter") + wide("W") + struct.pack("<fII", 1, 1, 2) + matrix
nodes += wide("float") + wide("Times") + wide("z")
v1 = wide("BCN") + wide("BVersion") + u64(14) + wide("EVersion") + u64(3) + wide("BNodeList") + nodes + wide("ENodeList")
v1 += wide("BRelation") + wide("x") + u64(0) + wide("W") + u64(0) + wide("z") + u64(2) + wide("W") + wide("x")
v1 += wide("ERelation") + wide("BRootNodes") + wide("BFeatureNodes") + u64(1) + wide("x") + wide("EFeatureNodes")
v1 += wide("BOutputNodes") + u64(1) + wide("z") + wide("EOutputNodes") + wide("ERootNodes") + wide("ECN")
(out / "tiny_v1.cmf").write_bytes(v1)

v2 = subprocess.run(
    ["protoc", f"-I{proto}", "--encode=CNTK.proto.Dictionary", "cntk.proto"],
    input=(here / "tiny.txtpb").read_bytes(), capture_output=True, check=True,
).stdout
(out / "tiny_v2.model").write_bytes(v2)
