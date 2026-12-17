"""Independent Darknet cfg -> weights layout (lab only, stdlib + optional numpy).

Usage: python -I darknet_layout.py CFG [WEIGHTS]
"""
import struct
import sys


def read_cfg(path):
    secs = []
    for ln, raw in enumerate(open(path, "rb").read().split(b"\n"), 1):
        s = bytes(c for c in raw if c not in b" \t\r\n").decode()
        if not s or s[0] in "#;":
            continue
        if s[0] == "[":
            secs.append([s, {}, ln])
        else:
            k, _, v = s.partition("=")
            secs[-1][1].setdefault(k, v)  # first wins
    return secs


def oi(o, k, d):
    v = o.get(k)
    if v is None:
        return d
    n = ""
    for ch in v:
        if ch in "-+" and not n or ch.isdigit():
            n += ch
        else:
            break
    return int(n) if n not in ("", "-", "+") else 0


def layout(secs):
    net = secs[0][1]
    h, w, c = oi(net, "height", 0), oi(net, "width", 0), oi(net, "channels", 0)
    outs = []
    tensors = []
    for i, (typ, o, ln) in enumerate(secs[1:]):
        t = typ.strip("[]")
        ts = []
        if t in ("convolutional", "conv"):
            n, size, groups = oi(o, "filters", 1), oi(o, "size", 1), oi(o, "groups", 1)
            stride = oi(o, "stride", 1)
            sx, sy = oi(o, "stride_x", stride), oi(o, "stride_y", stride)
            pad = size // 2 if oi(o, "pad", 0) else oi(o, "padding", 0)
            bn = oi(o, "batch_normalize", 0)
            ts.append(("biases", (n,)))
            if bn and not oi(o, "dontloadscales", 0):
                ts += [("scales", (n,)), ("rolling_mean", (n,)), ("rolling_variance", (n,))]
            ts.append(("weights", (n, c // groups, size, size)))
            h, w, c = (h + 2 * pad - size) // sy + 1, (w + 2 * pad - size) // sx + 1, n
        elif t in ("connected", "conn"):
            out = oi(o, "output", 1)
            inp = c * h * w
            ts += [("biases", (out,)), ("weights", (out, inp))]
            if oi(o, "batch_normalize", 0):
                ts += [("scales", (out,)), ("rolling_mean", (out,)), ("rolling_variance", (out,))]
            h, w, c = 1, 1, out
        elif t in ("maxpool", "max"):
            size = oi(o, "size", 1)
            stride = oi(o, "stride", 1)
            sx, sy = oi(o, "stride_x", stride), oi(o, "stride_y", stride)
            pad = oi(o, "padding", size - 1)
            h, w = (h + pad - size) // sy + 1, (w + pad - size) // sx + 1
        elif t in ("avgpool", "avg"):
            h, w = 1, 1
        elif t == "route":
            idx = [int(x) for x in o["layers"].split(",") if x]
            idx = [i + x if x < 0 else x for x in idx]
            c = sum(outs[x][2] for x in idx) // oi(o, "groups", 1)
            h, w = outs[idx[0]][0], outs[idx[0]][1]
        elif t == "upsample":
            s = oi(o, "stride", 2)
            h, w = (h * s, w * s) if s > 0 else (h // -s, w // -s)
        elif t == "reorg":
            s = oi(o, "stride", 1)
            h, w, c = h // s, w // s, c * s * s
        elif t in ("shortcut", "yolo", "region", "detection", "dropout", "softmax", "soft", "cost", "activation"):
            if t == "shortcut" and oi(o, "weights_type", 0) != 0:
                raise SystemExit(f"layer {i}: shortcut weights_type unsupported")
        else:
            raise SystemExit(f"layer {i}: unsupported type {t}")
        if oi(o, "dontload", 0):
            ts = []
        outs.append((h, w, c))
        for name, shp in ts:
            cnt = 1
            for d in shp:
                cnt *= d
            tensors.append((i, t, name, shp, cnt))
    return outs, tensors


if __name__ == "__main__":
    secs = read_cfg(sys.argv[1])
    outs, tensors = layout(secs)
    total = sum(t[4] for t in tensors)
    print(f"{sys.argv[1]}: sections={len(secs)} layers={len(outs)} tensors={len(tensors)} floats={total}")
    if len(sys.argv) > 2:
        b = open(sys.argv[2], "rb").read()
        ma, mi, rev = struct.unpack_from("<iii", b)
        hs = 20 if (ma * 10 + mi) >= 2 and ma < 1000 and mi < 1000 else 16
        print(f"  header=({ma},{mi},{rev}) hdr={hs} expected={hs + 4 * total} actual={len(b)} match={hs + 4 * total == len(b)}")
        import numpy as np
        p = np.frombuffer(b, "<f4", offset=hs)
        off = 0
        bad = []
        nvar = 0
        for (i, t, name, shp, cnt) in tensors:
            seg = p[off:off + cnt]
            if name == "rolling_variance":
                nvar += 1
                if not (seg > 0).all():
                    bad.append((i, name))
            if not np.isfinite(seg).all():
                bad.append((i, name, "nonfinite"))
            off += cnt
        print(f"  BN variance slices checked={nvar} all_positive={not bad} bad={bad[:5]}")
        # negative control: shift every boundary by one float
        neg = 0
        off = 0
        for (i, t, name, shp, cnt) in tensors:
            if name == "rolling_variance" and not (p[off + 1:off + 1 + cnt] > 0).all():
                neg += 1
            off += cnt
        print(f"  control (+1 float shift): variance slices with non-positive values={neg}/{nvar}")
