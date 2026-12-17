"""Darknet axis-order oracle (lab only; needs numpy). Never imported by pparse or the unit tests.

  python -I check.py gen DIR     write conv/conn .weights and *_in.bin (seeded) next to conv.cfg/conn.cfg
  (run the reference build: see ../README.md)
  python -I check.py check DIR   compare *_out.bin from Darknet with numpy for each candidate layout
"""
import struct
import sys

import numpy as np


def gen(d):
    rng = np.random.default_rng(1)
    hdr = struct.pack("<iiiQ", 0, 2, 0, 1234)
    b = rng.normal(size=6); s = rng.uniform(.5, 2, 6); m = rng.normal(size=6); v = rng.uniform(.5, 2, 6)
    w = rng.normal(size=6 * 2 * 3 * 3)
    open(f"{d}/conv.weights", "wb").write(hdr + np.concatenate([b, s, m, v, w]).astype("<f4").tobytes())
    open(f"{d}/conv_in.bin", "wb").write(rng.normal(size=4 * 5 * 5).astype("<f4").tobytes())
    b = rng.normal(size=5); w = rng.normal(size=30); s = rng.uniform(.5, 2, 5); m = rng.normal(size=5)
    v = rng.uniform(.5, 2, 5)
    open(f"{d}/conn.weights", "wb").write(hdr + np.concatenate([b, w, s, m, v]).astype("<f4").tobytes())
    open(f"{d}/conn_in.bin", "wb").write(rng.normal(size=6).astype("<f4").tobytes())


def check(d):
    p = np.frombuffer(open(f"{d}/conv.weights", "rb").read(), "<f4", offset=20)
    b, s, m, v, w = p[:6], p[6:12], p[12:18], p[18:24], p[24:]
    x = np.fromfile(f"{d}/conv_in.bin", "<f4").reshape(4, 5, 5)
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    y = np.fromfile(f"{d}/conv_out.bin", "<f4").reshape(6, 25)

    def conv(W):  # W [n, c/groups, k, k], groups=2
        out = np.zeros((6, 5, 5))
        for o in range(6):
            g = o // 3
            for i in range(5):
                for j in range(5):
                    out[o, i, j] = (W[o] * xp[g * 2:(g + 1) * 2, i:i + 3, j:j + 3]).sum()
        out = out.reshape(6, 25)
        return ((out - m[:, None]) / np.sqrt(v[:, None] + 1e-6)) * s[:, None] + b[:, None]

    for label, W in [("OIHW [n,c/g,k,k]", w.reshape(6, 2, 3, 3)),
                     ("[c/g,n,k,k]", w.reshape(2, 6, 3, 3).transpose(1, 0, 2, 3))]:
        print("conv", label, "max|err|=%.2e" % np.abs(conv(W) - y).max())
    r = np.frombuffer(open(f"{d}/conn.weights", "rb").read(), "<f4", offset=20)
    b, W, s, m, v = r[:5], r[5:35], r[35:40], r[40:45], r[45:50]
    xi = np.fromfile(f"{d}/conn_in.bin", "<f4")
    yo = np.fromfile(f"{d}/conn_out.bin", "<f4")
    for label, WW in [("[outputs,inputs]", W.reshape(5, 6)), ("[inputs,outputs]", W.reshape(6, 5).T)]:
        z = (WW @ xi - m) / np.sqrt(v + 1e-6) * s + b
        print("connected b,W,s,m,v", label, "max|err|=%.2e" % np.abs(z - yo).max())


if __name__ == "__main__":
    {"gen": gen, "check": check}[sys.argv[1]](sys.argv[2])
