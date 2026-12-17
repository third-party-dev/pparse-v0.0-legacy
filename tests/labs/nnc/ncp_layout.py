"""NNC3 / ENNC / NCP region map (lab oracle, stdlib only; never imported by pparse).

Usage: python -I ncp_layout.py [--json] FILE...
Asserts that the known regions do not overlap and that every byte outside them is zero.
Layout evidence: docs/formats/FORMAT-nnc.md.
"""
import json
import os
import struct
import sys

MAGIC1, MAGIC2 = 0x0C0FFEE0, 0xC0DEC0DE
# version -> header size, body_offset field, {vector: (offset field, count field, record size)}
V27 = {"address": (0x40, 0x44, 16), "memory": (0x48, 0x4C, 36), "pwrest": (0x50, 0x54, 16),
       "interruption": (0x58, 0x5C, 28), "group": (0x60, 0x64, 68), "thread": (0x68, 0x6C, 28),
       "constant": (0x70, 0x74, 12), "cu": (0x78, 0x7C, 16), "ntc": (0x80, None, 4), "llc": (0xA4, 0xA8, 16)}
NAMES28 = ["address", "memory", "group", "thread", "interruption", "descriptor", "kernel", "pwrest", "llc"]
SIZES28 = [16, 104, 60, 24, 28, 20, 72, 16, 16]
V28 = {n: (0x184 + 12 * i, 0x188 + 12 * i, s) for i, (n, s) in enumerate(zip(NAMES28, SIZES28))}
NAMES29 = ["address", "memory", "group", "thread", "interruption"]
V29 = {n: (0x1D8 + 12 * i, 0x1DC + 12 * i, s) for i, (n, s) in enumerate(zip(NAMES29, [24, 104, 68, 72, 28]))}
V29["llc"] = (0x1D8 + 12 * 7, 0x1DC + 12 * 7, 16)
LAYOUT = {27: (0x1B0, 0x88, V27), 28: (0x22C, 0x7C, V28), 29: (0x280, 0xCC, V29)}
# address record: (offset field, size field); group record: (isa offset, isa size)
ADDRESS = {27: (4, 12), 28: (4, 12), 29: (4, 20)}
GROUP = {27: (60, 64), 28: (28, 36), 29: (36, 44)}
DATA = {27: {7: "weight", 10: "cdata", 13: "cucode"}, 28: {8: "weight", 9: "cdata", 7: "cucode"}}
DATA[29] = DATA[28]


def u32(d, at):
    return struct.unpack_from("<I", d, at)[0]


def regions(d):
    out, sections = [], []
    if d[:4] == b"NNC3":
        count = u32(d, 0x18)
        fb, fb_size = u32(d, 8), struct.unpack_from("<Q", d, 0x10)[0]
        out += [(0, 0x20 + 24 * count, "nnc3_header"), (fb, fb_size, "ennc_flatbuffer")]
        for i in range(count):
            index, _, off, size = struct.unpack_from("<IIQQ", d, 0x20 + 24 * i)
            assert index == i + 1 and (fb + off) % 4096 == 0
            sections.append((fb + off, size))
        ncp = sections[0][0]
    else:
        assert d[4:8] == b"ENNC"
        ncp = d.index(struct.pack("<I", MAGIC1))
    version = u32(d, ncp + 4)
    size, body_field, vectors = LAYOUT[version]
    assert u32(d, ncp) == MAGIC1 and u32(d, ncp + size - 4) == MAGIC2
    body, body_size = ncp + u32(d, ncp + body_field), u32(d, ncp + body_field + 4)
    if sections:
        assert body + body_size == ncp + sections[0][1]
    else:
        out += [(0, ncp, "ennc_flatbuffer"), (body + body_size, len(d) - body - body_size, "ennc_flatbuffer_tail")]
    out.append((ncp, size, "ncp_header"))
    at = {}
    for name, (of, cf, rec) in vectors.items():
        off, n = u32(d, ncp + of), u32(d, ncp + cf) if cf else 1
        at[name] = (ncp + off, n)
        if n:
            out.append((ncp + off, n * rec, "ncp_" + name))
    g, (io, sz) = at["group"], GROUP[version]
    for i in range(g[1]):
        rec = g[0] + i * vectors["group"][2]
        out.append((body + u32(d, rec + io), u32(d, rec + sz), f"isa[{i}]"))
    data_base = ncp if version == 27 else body  # v27: header relative; v28+: body relative
    (ma, mn), (aa, an), seen = at["memory"], at["address"], {}
    for i in range(mn):
        rec = ma + i * vectors["memory"][2]
        kind = DATA[version].get(u32(d, rec))
        if kind is None:
            continue
        index = u32(d, rec + {27: 32}.get(version, 84))
        assert index < an
        a = aa + index * vectors["address"][2]
        off, n = u32(d, a + ADDRESS[version][0]), u32(d, a + ADDRESS[version][1])
        if not n:
            continue
        start = data_base + off
        if len(sections) == 3 and kind in ("weight", "cdata"):
            start, n2 = sections[{"weight": 1, "cdata": 2}[kind]]
            assert n2 == n
        k = seen[kind] = seen.get(kind, -1) + 1
        out.append((start, n, f"{kind}[{k}]"))
    return version, sorted(out)


def check(d):
    version, regs = regions(d)
    cur, padding = 0, 0
    for start, n, name in regs:
        assert start >= cur, f"{name} overlaps at {start:#x}"
        assert not any(d[cur:start]), f"non-zero bytes before {name}"
        padding += start - cur
        cur = start + n
    assert cur <= len(d) and not any(d[cur:])
    return version, regs, padding + len(d) - cur


if __name__ == "__main__":
    as_json, files = sys.argv[1] == "--json", [a for a in sys.argv[1:] if a != "--json"]
    result = {}
    for fn in files:
        data = open(fn, "rb").read()
        version, regs, padding = check(data)
        result[os.path.basename(fn)] = {"size": len(data), "ncp_version": version, "zero_padding": padding,
                                        "regions": [[n, s, z] for s, z, n in regs]}
        if not as_json:
            print(f"{os.path.basename(fn)} NCP v{version} size {len(data)} zero padding {padding}")
            for s, z, n in regs:
                print(f"  {s:#10x} {z:#10x} {n}")
    if as_json:
        print(json.dumps(result, indent=1))
