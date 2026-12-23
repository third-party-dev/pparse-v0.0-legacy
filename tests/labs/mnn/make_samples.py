"""``tiny.mnn`` + ``tiny.mnn.weight`` from ``tiny.json``, serialized by ``flatc`` with the shipped schema.

``python make_samples.py tests/data/mnn``
"""

import struct
import subprocess
import sys
from pathlib import Path

here = Path(__file__).parent
schema = Path(__file__).parents[3] / "src/thirdparty/pparse/data/fbs/mnn/MNN.fbs"
out = Path(sys.argv[1])
subprocess.run(["flatc", "-o", str(out), "--binary", str(schema), str(here / "tiny.json")], check=True, capture_output=True)
(out / "tiny.bin").rename(out / "tiny.mnn")
(out / "tiny.mnn.weight").write_bytes(struct.pack("<6f", 1, 2, 3, 4, 5, 6))
