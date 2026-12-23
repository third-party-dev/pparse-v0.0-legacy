"""Tiny MegEngine files: ``flatc`` buffers from JSON with the shipped schemas, in their containers.

``python make_samples.py tests/data/megengine``. The shipped schema is the V2 backup, whose identifier is
``mge2``; real dumps (and these fixtures) carry ``mgv2``.
"""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

here = Path(__file__).parent
schemas = Path(__file__).parents[3] / "src/thirdparty/pparse/data/fbs/megengine"


def flatc(schema, document):
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "doc.json"
        source.write_text(json.dumps(document))
        subprocess.run(["flatc", "-o", tmp, "--binary", str(schemas / schema), str(source)], check=True, capture_output=True)
        return next(p for p in Path(tmp).iterdir() if p.suffix != ".json").read_bytes()


out = Path(sys.argv[1])
model = bytearray(flatc("schema.fbs", json.loads((here / "tiny.json").read_text())))
model[4:8] = b"mgv2"
dump = struct.pack("<I", len(model)) + bytes(model)
(out / "tiny.mge").write_bytes(dump)
(out / "with_data.mge").write_bytes(b"mgbtest0" + struct.pack("<I", 1) + dump + b"TESTDATA")
packed = flatc("pack_model.fbs", {"models": [{"header": {"name": "m", "model_decryption_method": "NONE"}, "data": {"data": list(dump)}}]})
(out / "tiny_packed.mge").write_bytes(b"packed_model" + packed)
