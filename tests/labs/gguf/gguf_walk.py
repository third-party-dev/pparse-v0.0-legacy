"""Independent GGUF walker (stdlib only). Tiles a file into regions and checks invariants.

Usage: python -I gguf_walk.py FILE [--quiet]
"""
import json
import struct
import sys

# (elems/block, bytes/block) from ggml-common.h static_asserts (FORMAT-gguf.md table)
QT = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
      10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
      16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
      22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
      29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36),
      41: (128, 18), 42: (64, 18), 43: (1, 1)}
SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class R:
    def __init__(self, b, e):
        self.b, self.p, self.e = b, 0, e

    def u(self, f):
        v = struct.unpack_from(self.e + f, self.b, self.p)
        self.p += struct.calcsize(f)
        return v[0]

    def s(self):
        n = self.u("Q")
        v = self.b[self.p:self.p + n]
        assert len(v) == n, "short string"
        self.p += n
        return v.decode("utf-8", "replace")

    def val(self, t, depth=0):
        if t == 8:
            return self.s()
        if t == 9:
            et = self.u("I")
            n = self.u("Q")
            if et == 8 or et == 9:
                return [self.val(et, depth + 1) for _ in range(n)]
            sz = struct.calcsize(SC[et])
            out = list(struct.unpack_from(self.e + SC[et] * n, self.b, self.p)) if n < 64 else f"<{n} x type{et}>"
            self.p += sz * n
            return out
        return self.u(SC[t])


def walk(path):
    b = open(path, "rb").read()
    regions = []
    e = "<"
    assert b[:4] == b"GGUF", b[:4]
    ver = struct.unpack_from("<I", b, 4)[0]
    if ver & 0xFFFF == 0:
        e = ">"
        ver = struct.unpack_from(">I", b, 4)[0]
    r = R(b, e)
    r.p = 8
    nt, nkv = r.u("Q"), r.u("Q")
    regions.append((0, 24, "header", f"v{ver} endian={e} tensors={nt} kv={nkv}"))
    kv = {}
    kvtypes = {}
    for i in range(nkv):
        st = r.p
        k = r.s()
        t = r.u("I")
        v = r.val(t)
        kv[k] = v
        kvtypes[k] = t
        regions.append((st, r.p - st, f"kv[{i}] {k}", f"type {t}"))
    infos = []
    for i in range(nt):
        st = r.p
        name = r.s()
        nd = r.u("I")
        dims = [r.u("Q") for _ in range(nd)]
        t = r.u("I")
        off = r.u("Q")
        infos.append(dict(name=name, dims=dims, type=t, offset=off, info_at=st, info_len=None))
        infos[-1]["info_len"] = r.p - st
    if nt:
        regions.append((infos[0]["info_at"], r.p - infos[0]["info_at"], "tensor_infos", f"{nt}"))
    align = kv.get("general.alignment", 32)
    end_infos = r.p
    data_start = (end_infos + align - 1) // align * align
    pad = b[end_infos:data_start]
    regions.append((end_infos, data_start - end_infos, "padding(pre-data)", f"align={align} allzero={pad.count(0) == len(pad)}"))
    running = 0
    tiled = True
    gaps_zero = True
    for ti in infos:
        n = 1
        for d in ti["dims"]:
            n *= d
        be, bb = QT.get(ti["type"], (None, None))
        nbytes = None if be is None else (n // be) * bb
        ti["n"] = n
        ti["nbytes"] = nbytes
        ti["div_ok"] = be is not None and ti["dims"][0] % be == 0
        if ti["offset"] != running:
            tiled = False
        if nbytes is None:
            break
        st = data_start + ti["offset"]
        regions.append((st, nbytes, f"tensor {ti['name']}", f"type {ti['type']} dims {ti['dims']}"))
        padded = (nbytes + align - 1) // align * align
        g = b[st + nbytes: st + padded]
        if g and g.count(0) != len(g):
            gaps_zero = False
        if g:
            regions.append((st + nbytes, len(g), "padding", f"align={align}"))
        running = ti["offset"] + padded
    data_end = data_start + running
    trailing = len(b) - data_end
    return dict(path=path, size=len(b), version=ver, endian=e, n_tensors=nt, n_kv=nkv,
                alignment=align, kv_end=infos[0]["info_at"] if infos else r.p, infos_end=end_infos,
                data_start=data_start, data_size=running, data_end=data_end, trailing=trailing,
                tiled=tiled, gaps_zero=gaps_zero, pre_pad_zero=pad.count(0) == len(pad),
                all_dims0_divisible=all(t["div_ok"] for t in infos),
                types=sorted({t["type"] for t in infos}),
                kv_keys={k: kvtypes[k] for k in kv},
                kv_small={k: v for k, v in kv.items() if not isinstance(v, (list, str)) or (isinstance(v, str) and len(v) < 80)},
                first_tensors=[(t["name"], t["dims"], t["type"], t["offset"], t["nbytes"]) for t in infos[:4]],
                regions=regions)


if __name__ == "__main__":
    res = walk(sys.argv[1])
    if "--regions" not in sys.argv:
        res.pop("regions")
    print(json.dumps(res, indent=1, default=str))
