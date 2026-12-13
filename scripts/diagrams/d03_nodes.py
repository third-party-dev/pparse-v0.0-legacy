"""D03: nodes: every result is a tree, and values load lazily. See PLAN-diagrams.md.

Run:  python3 d03_nodes.py [out.svg]
"""

from __future__ import annotations

import sys

from kit import *  # noqa: F401,F403

W, H = 960, 700
NH = 62.0


def node(by, lb, x, y, w, where, value, loaded=True, ident=None):
    fill, stroke, dash = (OK_FILL, OK_STROKE, None) if loaded else (LOST_FILL, LOST_STROKE, "6 4")
    by.append(rect(x, y, w, NH, fill, stroke, sw=2.4, rx=10, dash=dash, ident=ident))
    lb.append(text(x + 14, y + 23, f"Node  ·  {where}", size=14, fill=INK_SOFT, anchor="start"))
    lb.append(text(x + 14, y + 47, value, size=16, weight="700", anchor="start", italic=not loaded, fill=INK if loaded else INK_SOFT))


def main(out: str) -> None:
    d = Doc(
        W,
        H,
        "Every result is a tree of nodes",
        "A parse result is a tree of Node objects. Each node covers a range of bytes and holds a value: a "
        "dictionary, an array, a single value, or another node. A node's value can be not loaded yet; reading it "
        "loads it, and unload() frees it again.",
        "d03",
    )
    bg, by, ar, lb, co = (d.layer(n) for n in ("background", "bytes", "arrows", "labels", "callouts"))
    bg.append(rect(0, 0, W, H, "#ffffff", "none", sw=0, ident="page"))
    lb.append(text(W / 2, 44, "Every result is a tree of nodes", size=24, weight="700"))
    lb.append(text(W / 2, 70, "A node's value is a dictionary, an array, a single value or another node, or it is not loaded yet.", size=16, fill=INK_SOFT))

    # --- tree ---
    CY = [106, 186, 266, 346]  # child tops
    cx0, cw = 390, 230
    rx0, rw = 30, 210
    root_y = (CY[0] + CY[-1]) / 2
    node(by, lb, rx0, root_y, rw, "bytes 0 to 4999", "dictionary, 4 entries", ident="node-root")
    lb.append(text(rx0 + rw / 2, root_y - 10, "the root of the tree", size=14, fill=INK_SOFT))

    kids = [
        ("width", "bytes 8 to 11", "scalar: 640", True),
        ("tags", "bytes 12 to 40", "array: \"cat\", \"indoor\"", True),
        ("meta", "bytes 41 to 60", "another node", True),
        ("pixels", "bytes 61 to 4999", "not loaded yet", False),
    ]
    trunk = 280
    ar.append(path(f"M{rx0 + rw},{root_y + NH / 2} H{trunk}", stroke=INK_SOFT, sw=2))
    ar.append(line(trunk, CY[0] + NH / 2, trunk, CY[-1] + NH / 2, INK_SOFT, sw=2))
    for y, (key, where, val, ok) in zip(CY, kids):
        ar.append(line(trunk, y + NH / 2, cx0, y + NH / 2, INK_SOFT, sw=2))
        lb.append(text((trunk + cx0) / 2, y + NH / 2 - 8, f'"{key}"', size=15, weight="700"))
        node(by, lb, cx0, y, cw, where, val, ok, ident=f"node-{key}")
    # meta's value is another node
    gx, gy = 690, CY[2]
    ar.append(arrow(cx0 + cw + 3, gy + NH / 2, gx - 3, gy + NH / 2, stroke=INK_SOFT, sw=2.2))
    node(by, lb, gx, gy, 240, "bytes 45 to 60", 'scalar: "v2"', True, ident="node-meta-inner")
    # the unloaded node's bytes are on disk
    lb.append(text(cx0 + cw + 20, CY[3] + NH / 2 + 6, "4939 bytes waiting in the file", size=14, fill=INK_SOFT, anchor="start", italic=True))

    # --- lifecycle ---
    co.append(line(40, 440, W - 40, 440, "#dcdcdc", sw=1.5))
    co.append(text(40, 476, "Lazy: parsed only when asked", size=20, weight="700", anchor="start"))
    co.append(text(40, 500, 'Take the "pixels" node from above.', size=14, fill=INK_SOFT, anchor="start"))
    ly = 528
    lx, rxl, bw = 60, 600, 300
    node(by, lb, lx, ly, bw, "bytes 61 to 4999", "not loaded yet", False, ident="life-before")
    node(by, lb, rxl, ly, bw, "bytes 61 to 4999", "loaded: now in memory", True, ident="life-after")
    # two arrows between them
    ar.append(arrow(lx + bw + 4, ly + 20, rxl - 4, ly + 20, stroke=INK, sw=2.6, head="ink"))
    ar.append(arrow(rxl - 4, ly + 44, lx + bw + 4, ly + 44, stroke=INK_SOFT, sw=2.6, dash="7 5"))
    mid = (lx + bw + rxl) / 2
    lb.append(text(mid, ly + 8, "you read node.value", size=14, weight="700"))
    lb.append(text(mid, ly + 66, "node.unload() frees the memory", size=14, weight="700", fill=INK_SOFT))
    lb.append(text(lx + bw / 2, ly + 88, "Only its position and length are kept:", size=14, fill=INK_SOFT))
    lb.append(text(lx + bw / 2, ly + 106, "a few bytes of memory.", size=14, fill=INK_SOFT))
    lb.append(text(rxl + bw / 2, ly + 88, "pparse reads just those bytes, parses them,", size=14, fill=INK_SOFT))
    lb.append(text(rxl + bw / 2, ly + 106, "and fills in the value.", size=14, fill=INK_SOFT))
    lb.append(text(W / 2, 672, "The node always remembers where its bytes are, so it can be loaded, dropped and loaded again.", size=14, italic=True))

    write(d, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else default_out("03-nodes.svg"))
