"""D08: files bigger than memory: keep the map, fetch the pages. See PLAN-diagrams.md.

Run:  python3 d08_bigger_than_memory.py [out.svg]
"""

from __future__ import annotations

import sys

from kit import *  # noqa: F401,F403

W, H = 960, 730
X0, X1 = 40.0, 920.0
SY, SH = 118.0, 52.0
SEGS = [  # (fraction start, end, name, size)
    (0.0, 0.18, "header", "tiny"),
    (0.18, 0.385, "embeddings", "40 GB"),
    (0.385, 0.59, "layer 1", "60 GB"),
    (0.59, 0.795, "layer 2", "60 GB"),
    (0.795, 1.0, "output", "40 GB"),
]
NH = 58.0


def fx(f):
    return X0 + f * (X1 - X0)


def main(out: str) -> None:
    d = Doc(
        W,
        H,
        "Parsing a file bigger than memory",
        "A 200 GB model file on a 16 GB machine. Only the layout (names, sizes, byte positions) is kept in memory "
        "as a tree. Each large area is a placeholder that knows where it starts and how long it is. Asking for a "
        "slice reads just those bytes.",
        "d08",
    )
    bg, by, ar, lb, co = (d.layer(n) for n in ("background", "bytes", "arrows", "labels", "callouts"))
    bg.append(rect(0, 0, W, H, "#ffffff", "none", sw=0, ident="page"))
    lb.append(text(W / 2, 44, "A 200 GB file on a 16 GB machine", size=24, weight="700"))
    lb.append(text(W / 2, 70, "Keep the map in memory. Leave the pages on disk until someone asks.", size=16, fill=INK_SOFT))

    # file on disk
    lb.append(text(40, 104, "On disk: model.safetensors", size=17, weight="700", anchor="start"))
    for a, b, name, size in SEGS:
        header = name == "header"
        by.append(rect(fx(a), SY, fx(b) - fx(a), SH, RAW_FILL, RAW_STROKE, sw=2, ident=f"seg-{name}"))
        lb.append(text((fx(a) + fx(b)) / 2, SY + 23, name, size=16, weight="700"))
        lb.append(text((fx(a) + fx(b)) / 2, SY + 42, size, size=14, fill=INK_SOFT))
    lb.append(text(X0, SY + SH + 22, "0", size=14, fill=INK_SOFT, anchor="start"))
    lb.append(text(X1, SY + SH + 22, "200 GB", size=14, fill=INK_SOFT, anchor="end"))
    lb.append(text(560, SY + SH + 22, "(not to scale)", size=14, fill=INK_SOFT, italic=True))

    # the window the reader asks for, inside layer 1
    wx0, wx1 = fx(0.385) + 1, fx(0.385) + 13
    by.append(rect(wx0, SY, wx1 - wx0, SH, WINDOW_FILL, WINDOW_STROKE, sw=2.5, ident="requested-slice"))

    # memory box
    my, mh = 286.0, 250.0
    by.append(rect(40, my, 880, mh, MACHINE_FILL, MACHINE_STROKE, sw=2.5, rx=0, ident="memory"))
    lb.append(text(134, my + 28, "Memory: 16 GB", size=19, weight="700", anchor="start"))
    lb.append(text(904, my + mh - 16, "In use by this whole parse: a few MB", size=15, weight="700", anchor="end"))
    ny = my + 56
    # root node: the parsed layout
    rx0, rw = 50.0, 150.0
    by.append(rect(rx0, ny, rw, NH, OK_FILL, OK_STROKE, sw=2.4, rx=10, ident="node-layout"))
    lb.append(text(rx0 + 12, ny + 23, "Node · layout", size=14, fill=INK_SOFT, anchor="start"))
    lb.append(text(rx0 + 12, ny + 45, "parsed in full", size=16, weight="700", anchor="start"))
    ar.append(line(fx(0.09), SY + SH, fx(0.09), ny, OK_STROKE, sw=2.6))
    # placeholders for the big areas
    for a, b, name, size in SEGS[1:]:
        cx = (fx(a) + fx(b)) / 2
        by.append(rect(cx - 75, ny, 150, NH, LOST_FILL, LOST_STROKE, sw=2.4, rx=10, dash="6 4", ident=f"node-{name}"))
        lb.append(text(cx - 63, ny + 23, name, size=16, weight="700", anchor="start"))
        lb.append(text(cx - 63, ny + 45, f"not loaded · {size}", size=14, fill=INK_SOFT, anchor="start", italic=True))
        ar.append(line(cx, SY + SH, cx, ny, LOST_STROKE, sw=2, dash="6 5"))

    # the request: rows 0 to 3 of layer 1
    bx, by_ = 322.0, ny + NH + 34
    ar.append(arrow((wx0 + wx1) / 2, SY + SH + 3, (wx0 + wx1) / 2, by_ - 3, stroke=INK, sw=3.2, head="ink"))
    by.append(rect(bx, by_, 196, 44, OK_FILL, OK_STROKE, sw=2.4, rx=8, ident="loaded-slice"))
    lb.append(text(bx + 12, by_ + 19, "rows 0 to 3", size=15, weight="700", anchor="start"))
    lb.append(text(bx + 12, by_ + 37, "8 MB, in memory now", size=14, anchor="start"))
    lb.append(text(bx + 212, by_ + 18, "You asked for these rows:", size=14, weight="700", anchor="start"))
    lb.append(text(bx + 212, by_ + 36, "only those bytes were read.", size=14, anchor="start"))

    lb.append(text(56, by_ + 78, "Each placeholder knows only where its bytes start and how long they are.", size=14, fill=INK_SOFT, italic=True, anchor="start"))

    # takeaways
    cols = [
        ("The layout stays", ["Names, sizes and byte positions", "are tiny, so they are always", "kept. That is the whole tree."]),
        ("The bulk stays on disk", ["Each big area is a placeholder", "that knows where it starts and", "how long it is. Nothing more."]),
        ("Pieces come on demand", ["Ask for a slice and pparse reads", "just those bytes. Nothing else", "is touched."]),
    ]
    for i, (head, rows) in enumerate(cols):
        x = 40 + i * 305
        co.append(text(x, 578, head, size=17, weight="700", anchor="start"))
        co.extend(lines(x, 602, rows, size=14, fill=INK_SOFT, anchor="start", lead=19))
    co.append(line(40, 668, W - 40, 668, "#dcdcdc", sw=1.5))
    co.append(text(W / 2, 694, "If memory gets tight, pparse first unloads old results (they can be read again).", size=14, italic=True))
    co.append(text(W / 2, 714, "Only if that is not enough does it refuse a read.", size=14, italic=True))
    write(d, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else default_out("08-bigger-than-memory.svg"))
