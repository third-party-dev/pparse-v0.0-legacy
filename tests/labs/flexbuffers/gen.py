"""Write FlexBuffers samples with the reference Python builder, plus what each should parse to.

Needs the ``flatbuffers`` package (tested with 23.5.26). Lab use only: pparse and
its unit tests never import it. ``test_oracle`` in
tests/unit/test_flexbuffers_parser.py compares pparse with the ``.oracle.json``
files and skips while there are none.

    python3 tests/labs/flexbuffers/gen.py [output directory]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from flatbuffers import flexbuffers


def _misc() -> bytes:
    builder = flexbuffers.Builder()
    with builder.Vector():
        builder.IndirectInt(5)
        builder.IndirectFloat(1.5)
        builder.TypedVectorFromElements([1, 2, 3])
        builder.FixedTypedVectorFromElements([1.0, 2.0])
        builder.String("x" * 300)
    return bytes(builder.Finish())


SAMPLES = {
    "scalar": 13,
    "double": 0.1,
    "blob": bytearray(b"\x01\x02\x03"),
    "vector": [1, 70000, -(2**40), 2**62],
    "mixed": [1, "hi", 2.5, True, None],
    "map": {"a": 1, "b": [1, 2, 3], "s": "hi"},
    "maps": [{"k": 1}, {"k": 2}],
    "empty": {"v": [], "m": {}, "s": "", "b": bytearray()},
    "large": {f"key{i:03}": [i, f"value {i}", i / 7] for i in range(300)},
}


def plain(value: object) -> object:
    return json.loads(json.dumps(value, default=lambda b: {"blob": bytes(b).hex()}))


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    buffers = {name: bytes(flexbuffers.Dumps(value)) for name, value in SAMPLES.items()}
    buffers["misc"] = _misc()
    for name, data in buffers.items():
        expected = plain(flexbuffers.Loads(data))
        (out / f"{name}.bin").write_bytes(data)
        (out / f"{name}.oracle.json").write_text(json.dumps(expected))
        print(f"{name}: {len(data)} bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "samples")
