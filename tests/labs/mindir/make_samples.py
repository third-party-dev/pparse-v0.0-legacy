"""``tiny.mindir`` (and its external data file) from ``tiny.txtpb``, encoded by ``protoc``.

``python make_samples.py tests/data/mindir``
"""

import subprocess
import sys
from pathlib import Path

proto = Path(__file__).parents[3] / "src/thirdparty/pparse/data/proto"
out = Path(sys.argv[1])
encoded = subprocess.run(
    ["protoc", f"--proto_path={proto}", "--encode=mind_ir.ModelProto", "mind_ir.proto"],
    input=Path(__file__).with_name("tiny.txtpb").read_bytes(), capture_output=True, check=True,
).stdout
(out / "tiny.mindir").write_bytes(encoded)
(out / "tiny_variables").mkdir(exist_ok=True)
(out / "tiny_variables" / "data_0").write_bytes(bytes(range(8)))
