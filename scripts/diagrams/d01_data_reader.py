"""D01: many readers, one file (Data / Cursor / Range). See PLAN-diagrams.md.

Run:  python3 d01_data_reader.py [out.svg]
"""

from __future__ import annotations

import sys

from kit import *  # noqa: F401,F403

W, H = 960, 700
SX0, SX1 = 80.0, 880.0  # the file's bytes: byte 0 .. byte 1000
SY, SH = 336.0, 50.0


def bx(b: float) -> float:
    return SX0 + b * (SX1 - SX0) / 1000.0


def main(out: str) -> None:
    d = Doc(
        W,
        H,
        "Many readers, one file",
        "One Data object is the only code that touches the file. Cursors (a position) and Ranges (a position "
        "with a fenced window) are cheap bookmarks that read through it. A Range refuses reads outside its window.",
        "d01",
    )
    bg, by, ar, lb, co = (d.layer(n) for n in ("background", "bytes", "arrows", "labels", "callouts"))
    bg.append(rect(0, 0, W, H, "#ffffff", "none", sw=0, ident="page"))
    lb.append(text(W / 2, 44, "Many readers, one file", size=24, weight="700"))
    lb.append(text(W / 2, 70, "Readers are cheap bookmarks. Only Data ever touches the file.", size=16, fill=INK_SOFT))

    # The Data frame with the file's bytes inside it
    by.append(rect(40, 272, 880, 196, MACHINE_FILL, MACHINE_STROKE, sw=2.5, rx=0, ident="data-frame"))
    by.append(rect(SX0, SY, SX1 - SX0, SH, RAW_FILL, RAW_STROKE, sw=2, ident="file-bytes"))
    lb.append(text(640, SY + SH / 2 + 6, "the file's bytes", size=16, fill=INK_SOFT))
    for b in (0, 250, 500, 750, 1000):
        by.append(line(bx(b), SY + SH, bx(b), SY + SH + 9, INK_SOFT, sw=1.8))
        lb.append(text(bx(b), SY + SH + 28, str(b), size=14, fill=INK_SOFT))
    lb.append(text(56, 452, "Data", size=18, weight="700", anchor="start"))
    lb.append(text(108, 452, "the one reading room for this file. The only code that opens it.", size=14, fill=INK_SOFT, anchor="start"))

    # The window of the Range (bytes 300..499)
    wa, wb = bx(300), bx(500)
    by.append(rect(wa, SY, wb - wa, SH, WINDOW_FILL, WINDOW_STROKE, sw=2.5, ident="range-window"))
    for xx in (wa, wb):
        by.append(line(xx, SY - 10, xx, SY + SH + 10, WINDOW_STROKE, sw=4))
    lb.append(text((wa + wb) / 2, SY + SH / 2 + 6, "bytes 300 to 499", size=15, weight="700"))

    # Readers (cards)
    cards = [
        (40, "Cursor", ["a bookmark: remembers", "where I am in the file"]),
        (355, "Range", ["a bookmark with fences:", "only bytes 300 to 499"]),
        (670, "Cursor", ["another bookmark,", "with its own position"]),
    ]
    for x, head, rows in cards:
        by.append(card(x, 92, 250, 100, rx=14, sw=2.2))
        lb.append(text(x + 125, 124, head, size=20, weight="700"))
        lb.extend(lines(x + 125, 148, rows, size=14, fill=INK_SOFT, lead=19))

    # Cursor pins and their arrows
    for card_cx, b in ((165, 60), (795, 850)):
        px = bx(b)
        ar.append(arrow(card_cx, 192, px, SY - 3, stroke=INK, sw=2.4, head="ink"))
        lb.append(text(px + 12, SY - 14, f"byte {b}", size=14, weight="700", anchor="start"))
    # Range arrow into the window, and a refused read
    ar.append(arrow(470, 192, (wa + wb) / 2, SY - 12, stroke=WINDOW_STROKE, sw=2.6, head="ink"))
    rx_ = bx(560)
    ar.append(line(500, 192, rx_, 240, CUT, sw=2.4, dash="7 5"))
    ar.append(icon_cross(rx_, 242, 11))
    lb.append(text(rx_ + 18, 238, "byte 560 is outside", size=14, fill=CUT, anchor="start", weight="700"))
    lb.append(text(rx_ + 18, 256, "the fences: refused", size=14, fill=CUT, anchor="start", weight="700"))

    # Takeaways
    cols = [
        (40, "One Data per source", ["A file, a web address or a", "memory buffer. Nobody else", "opens it."]),
        (350, "Readers are cheap", ["Make as many as you like.", "Each remembers its own", "position and fences."]),
        (660, "Nothing is copied", ["A 200 GB file costs almost", "nothing to open. The operating", "system caches the pages."]),
    ]
    for x, head, rows in cols:
        co.append(text(x, 516, head, size=17, weight="700", anchor="start"))
        co.extend(lines(x, 540, rows, size=14, fill=INK_SOFT, anchor="start", lead=19))
    co.append(line(40, 610, W - 40, 610, "#dcdcdc", sw=1.5))
    co.append(
        text(W / 2, 640, "Some Data have no file of their own: they build their bytes from another Data, such as the decompressed", size=14, italic=True))
    co.append(text(W / 2, 660, "contents of a gzip. Readers use them in exactly the same way.", size=14, italic=True))

    write(d, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else default_out("01-data-reader.svg"))
