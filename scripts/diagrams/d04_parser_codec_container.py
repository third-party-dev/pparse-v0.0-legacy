"""D04: parser, codec, container: three roles. See PLAN-diagrams.md.

Run:  python3 d04_parser_codec_container.py [out.svg]
"""

from __future__ import annotations

import sys

from kit import *  # noqa: F401,F403

W, H = 960, 710
COLW, GAP = 290.0, 15.0
TOP, BODY_H = 84.0, 300.0


def mini_node(by, x, y, w=44, h=20):
    by.append(rect(x, y, w, h, OK_FILL, OK_STROKE, sw=1.8, rx=4))


def main(out: str) -> None:
    d = Doc(
        W,
        H,
        "Parser, codec and container",
        "Three roles. A parser reads bytes into a tree of nodes. A codec rewrites bytes as other bytes, usually "
        "decompression. A container lists what is inside and hands over one item at a time. A worked example "
        "chains all three for weights.tar.gz.",
        "d04",
    )
    bg, by, ar, lb, co = (d.layer(n) for n in ("background", "bytes", "arrows", "labels", "callouts"))
    bg.append(rect(0, 0, W, H, "#ffffff", "none", sw=0, ident="page"))
    lb.append(text(W / 2, 44, "Three words that sound alike, three different jobs", size=24, weight="700"))
    lb.append(text(W / 2, 70, "Parser, codec and container each do one thing. Real files chain them.", size=16, fill=INK_SOFT))

    cols = [
        ("Parser", "Parser", "Reads bytes and works out what they mean.", "safetensors, ONNX, JSON, ELF, HDF5"),
        ("Codec", "Codec", "Rewrites bytes as other bytes, usually by decompressing.", "gzip, bzip2, xz, lz4, deflate"),
        ("Container", "Container", "Lists what is inside and hands over one item at a time.", "tar, zip, 7z, folders"),
    ]
    for i, (name, code, job, examples) in enumerate(cols):
        x = 30 + i * (COLW + GAP)
        by.append(card(x, TOP, COLW, BODY_H, fill="#ffffff", stroke=MACHINE_STROKE, sw=2.2, rx=12))
        by.append(rect(x, TOP, COLW, 54, MACHINE_FILL, MACHINE_STROKE, sw=2.2, rx=12))
        by.append(rect(x + 1, TOP + 30, COLW - 2, 24, MACHINE_FILL, "none", sw=0))
        co.append([icon_tree(x + 30, TOP + 28), icon_gear(x + 30, TOP + 28, r=9), icon_box(x + 30, TOP + 28)][i])
        lb.append(text(x + 58, TOP + 35, name, size=22, weight="700", anchor="start"))
        lb.extend(lines(x + 16, TOP + 86, wrap(job, 34), size=16, anchor="start", lead=21))
        lb.append(text(x + 16, TOP + BODY_H - 30, "Examples", size=14, weight="700", anchor="start", fill=INK_SOFT))
        lb.append(text(x + 16, TOP + BODY_H - 11, examples, size=14, anchor="start"))

    # mini graphics (y centre ~ 244)
    gy = TOP + 150
    # Parser: strip -> tree
    x = 30
    by.append(rect(x + 18, gy, 100, 28, RAW_FILL, RAW_STROKE, sw=2))
    ar.append(arrow(x + 126, gy + 14, x + 160, gy + 14, stroke=INK, sw=2.4, head="ink"))
    tx = x + 178
    mini_node(by, tx + 24, gy - 10, 48, 22)
    mini_node(by, tx, gy + 32, 44, 22)
    mini_node(by, tx + 52, gy + 32, 44, 22)
    ar.append(path(f"M{tx + 48},{gy + 12} L{tx + 22},{gy + 32} M{tx + 48},{gy + 12} L{tx + 74},{gy + 32}", stroke=OK_STROKE, sw=2))
    lb.append(text(x + 68, gy + 54, "bytes", size=14, fill=INK_SOFT))
    lb.append(text(tx + 48, gy + 80, "tree of nodes", size=14, fill=INK_SOFT))
    # Codec: small strip -> longer orange strip
    x = 30 + COLW + GAP
    by.append(rect(x + 14, gy, 70, 28, RAW_FILL, RAW_STROKE, sw=2))
    ar.append(arrow(x + 92, gy + 14, x + 134, gy + 14, stroke=INK, sw=2.4, head="ink"))
    by.append(rect(x + 142, gy, 134, 28, DERIVED_FILL, DERIVED_STROKE, sw=2))
    lb.append(text(x + 49, gy + 54, "compressed", size=14, fill=INK_SOFT))
    lb.append(text(x + 209, gy + 54, "plain bytes", size=14, fill=INK_SOFT))
    # Container: strip -> three entries
    x = 30 + 2 * (COLW + GAP)
    by.append(rect(x + 14, gy, 100, 28, RAW_FILL, RAW_STROKE, sw=2))
    ar.append(arrow(x + 122, gy + 14, x + 156, gy + 14, stroke=INK, sw=2.4, head="ink"))
    for k, nm in enumerate(("a.txt", "b.bin", "c.json")):
        yy = gy - 18 + k * 30
        by.append(card(x + 166, yy, 100, 24, fill="#ffffff", stroke=INK_SOFT, sw=1.8, rx=5))
        lb.append(text(x + 216, yy + 17, nm, size=14))
    lb.append(text(x + 64, gy + 54, "an archive", size=14, fill=INK_SOFT))
    lb.append(text(x + 216, gy + 80, "its entries", size=14, fill=INK_SOFT))

    # two-hats note
    ny = TOP + BODY_H + 18
    co.append(rect(30, ny, 900, 46, "#fafafa", "#9aa3ad", sw=1.6, rx=10, dash="6 4"))
    co.append(text(W / 2, ny + 20, "Many formats wear two hats. A zip file has a container (it lists its entries)", size=15))
    co.append(text(W / 2, ny + 38, "and a parser (it reads the zip's own structure into nodes).", size=15))

    # worked example
    wy = 498
    co.append(text(30, wy, "Worked example: weights.tar.gz", size=19, weight="700", anchor="start"))
    iy = wy + 60  # item row top
    IW, MW, G = 110.0, 128.0, 12.0
    xs, x = [], 32.0
    for k in range(7):
        xs.append(x)
        x += (IW if k % 2 == 0 else MW) + G
    items = [xs[0], xs[2], xs[4], xs[6]]
    machs = [xs[1], xs[3], xs[5]]
    # connecting arrows (behind machines)
    for a, b in zip(items, items[1:]):
        ar.append(arrow(a + IW + 2, iy + 22, b - 3, iy + 22, stroke=INK, sw=2.4, head="ink"))
    # items
    by.append(rect(items[0], iy + 8, IW, 28, RAW_FILL, RAW_STROKE, sw=2))
    by.append(rect(items[1], iy + 8, IW, 28, DERIVED_FILL, DERIVED_STROKE, sw=2))
    by.append(rect(items[2], iy + 8, IW, 28, "#ffffff", RAW_STROKE, sw=2))
    by.append(rect(items[2] + 30, iy + 8, 50, 28, RAW_FILL, RAW_STROKE, sw=2))
    tx = items[3] + 31
    mini_node(by, tx + 14, iy - 2, 40, 18)
    mini_node(by, tx - 8, iy + 28, 38, 18)
    mini_node(by, tx + 38, iy + 28, 38, 18)
    ar.append(path(f"M{tx + 34},{iy + 16} L{tx + 11},{iy + 28} M{tx + 34},{iy + 16} L{tx + 57},{iy + 28}", stroke=OK_STROKE, sw=2))
    names = ["weights.tar.gz", "weights.tar", "model.safetensors", "tree of nodes"]
    for xx, nm in zip(items, names):
        lb.append(text(xx + IW / 2, iy + 66, nm, size=14, weight="700"))
    subs = ["the file we have", "plain bytes", "one entry's bytes", "what you explore"]
    for xx, nm in zip(items, subs):
        lb.append(text(xx + IW / 2, iy + 84, nm, size=14, fill=INK_SOFT))
    # machines
    mdata = [("Codec", "gzip", icon_gear), ("Container", "tar", icon_box), ("Parser", "safetensors", icon_tree)]
    caps = [("undoes the", "compression"), ("lists the files,", "hands one over"), ("reads its structure", "into nodes")]
    for xx, (role, what, ic), cap in zip(machs, mdata, caps):
        co.append(card(xx, iy - 2, MW, 48, fill=MACHINE_FILL, stroke=MACHINE_STROKE, sw=2.2, rx=8))
        co.append(ic(xx + 20, iy + 22))
        co.append(text(xx + 38, iy + 18, role, size=14, weight="700", anchor="start"))
        co.append(text(xx + 38, iy + 36, what, size=14, anchor="start", fill=INK_SOFT))
        co.extend(lines(xx + MW / 2, iy - 26, list(cap), size=14, fill=INK_SOFT, lead=17))

    co.append(text(W / 2, 684, "Real files chain these roles, layer by layer, until there are bytes a parser understands.", size=14, italic=True))
    write(d, out)


def wrap(s: str, n: int):
    words, rows, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n and cur:
            rows.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    rows.append(cur)
    return rows


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else default_out("04-parser-codec-container.svg"))
