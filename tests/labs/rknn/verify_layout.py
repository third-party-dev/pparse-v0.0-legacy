"""Static Phase B measurements for the exact inputs in samples.json only."""

import hashlib
import json
import math
import struct
import sys
from pathlib import Path


def measure(path, manifest):
    if path.stat().st_size > 12000000:
        raise ValueError("outside fixture size range")
    with path.open("rb") as stream:
        data = stream.read(12000001)
    name = manifest[hashlib.sha256(data).hexdigest()]["id"]
    magic, version, size = struct.unpack_from("<8sQQ", data)
    assert magic == b"RKNN\0\0\0\0"
    start = 24 if version == 1 or name == "resize" else 64
    end = start + size

    def block(pos):
        (length,) = struct.unpack_from("<Q", data, pos)
        pos += 8
        assert pos + length <= len(data)
        return data[pos : pos + length], pos + length

    raw, stop = block(end)
    graph = json.loads(raw)
    assert len(graph["nodes"]) == graph["node_num"]
    print(name, len(data), hex(version), start, size, len(raw), graph["version"], len(graph["nodes"]))
    if name == "resize":
        custom, pos = block(stop)
        payload, stop = block(pos)
        (op,) = json.loads(custom)
        cursor = 0
        for key in ("vx_kernel_bin", "op_lib_x86", "op_lib_aarch64"):
            assert op[key + "_offset"] == cursor
            if key.startswith("op_lib"):
                assert payload[cursor : cursor + 4] == b"\x7fELF"
            cursor += op[key + "_len"]
        assert cursor == len(payload)
    assert stop == len(data)
    if version == 1:
        cursor = 0
        for tensor in sorted(graph["const_tensor"], key=lambda t: t["offset"]):
            assert tensor["offset"] == cursor
            width = {"VSI_NN_TYPE_INT32": 4, "VSI_NN_TYPE_UINT8": 1}[tensor["dtype"]["vx_type"]]
            assert math.prod(tensor["size"]) * width == tensor["len"]
            cursor += tensor["len"]
        assert cursor == size
    if data[start + 4 : start + 8] != b"RKNN":
        return

    def read(pos, fmt="I"):
        assert start <= pos and pos + struct.calcsize("<" + fmt) <= end
        return struct.unpack_from("<" + fmt, data, pos)[0]

    def target(pos):
        return pos + read(pos)

    def field(table, i):
        v = table - read(table, "i")
        slot = 4 + 2 * i
        offset = read(v + slot, "H") if slot < read(v, "H") else 0
        return table + offset if offset else None

    def scalar(table, i, fmt="I"):
        pos = field(table, i)
        return read(pos, fmt) if pos else 0

    def span(table, i, width=1):
        pos = field(table, i)
        if not pos:
            return 0, 0
        p = target(pos)
        n = read(p)
        assert p + 4 + n * width <= end
        return p + 4, n

    def vector(table, i, decode):
        p, n = span(table, i, 4)
        return [decode(p + 4 * k) for k in range(n)]

    root = target(start)
    sections = [span(z, 0) for z in vector(root, 4 if version == 2 else 20, target)]
    cursor = start
    for p, n in sorted(sections):
        if n:
            assert p >= cursor
            cursor = p + n
    print("  sections, bytes", len(sections), sum(n for _, n in sections))
    for g in vector(root, 2, target):
        tensors = vector(g, 0, target)
        nodes = vector(g, 1, target)
        refs = [
            idx
            for obj in [g, *nodes]
            for i in ((2, 3) if obj == g else (4, 5))
            for idx in vector(obj, i, lambda p: read(p, "i"))
        ]
        assert all(-1 <= idx < len(tensors) for idx in refs)
        constants = matches = physical = 0
        unresolved = set(refs) - {0, -1} - set(vector(g, 2, read))
        for node in nodes:
            unresolved.difference_update(vector(node, 5, read))
        for idx, t in enumerate(tensors):
            for i in (5, 6, 7):
                p, n = span(t, i)
                if p:
                    assert data[p + n] == 0
                    data[p : p + n].decode()
            for i in (3, 4, 8, 9, 10, 11, 15, 16, 17):
                span(t, i, 4)
            section = scalar(t, 18)
            assert section < len(sections)
            if section:
                unresolved.discard(idx)
            if scalar(t, 2, "B") in (4, 5):
                constants += 1
                p, n = sections[section]
                matches += n == scalar(t, 12)
                width = {1: 4, 2: 1, 3: 1, 4: 2, 5: 2, 6: 4, 7: 8, 10: 2}.get(scalar(t, 0, "B"))
                dims = vector(t, 3, read)
                physical += bool(width and dims and math.prod(dims) * width == n)
        print(
            "  tensors nodes constants size_matches physical_matches holes unresolved",
            len(tensors),
            len(nodes),
            constants,
            matches,
            physical,
            refs.count(-1),
            sorted(unresolved),
        )


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) < 2:
        sys.exit("Run python3 -I verify_layout.py FILE ... (assertions required)")
    samples = json.loads(Path(__file__).with_name("samples.json").read_text())
    for arg in sys.argv[1:]:
        measure(Path(arg), samples)
