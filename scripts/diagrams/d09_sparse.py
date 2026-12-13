"""D09: sparse files: holes that look like zeros. See PLAN-diagrams.md.

Run:  python3 d09_sparse.py [out.svg]
"""

from __future__ import annotations

import sys

from kit import *  # noqa: F401,F403

W, H = 960, 726
X0, X1 = 60.0, 900.0
SY, SH = 128.0, 56.0


def bx(mb):
    return X0 + mb / 1000.0 * (X1 - X0)


def main(out: str) -> None:
    d = Doc(
        W,
        H,
        "Sparse files: holes that look like zeros",
        "A sparse file reports a length of 1000 MB but only 500 MB is really stored. Reading a hole returns zeros, "
        "exactly like reading stored zeros, so reading cannot tell them apart. pparse asks the filesystem which "
        "parts are really stored.",
        "d09",
    )
    bg, by, ar, lb, co = (d.layer(n) for n in ("background", "bytes", "arrows", "labels", "callouts"))
    bg.append(rect(0, 0, W, H, "#ffffff", "none", sw=0, ident="page"))
    lb.append(text(W / 2, 44, "Holes that look like zeros", size=24, weight="700"))
    lb.append(text(W / 2, 70, "A sparse file says it is 1000 MB long, but only 500 MB of it is really stored.", size=16, fill=INK_SOFT))

    pieces = [
        (0, 250, "raw", ["stored"]),
        (250, 600, "lost", ["hole: never written"]),
        (600, 700, "raw", ["stored", "zeros"]),
        (700, 850, "lost", ["hole"]),
        (850, 1000, "raw", ["stored"]),
    ]
    for a, b, kind, label in pieces:
        fill, stroke, dash = STRIP_STYLE[kind]
        by.append(rect(bx(a), SY, bx(b) - bx(a), SH, fill, stroke, sw=2, dash=dash))
        cx = (bx(a) + bx(b)) / 2
        it = kind == "lost"
        if len(label) == 1:
            lb.append(text(cx, SY + SH / 2 + 5, label[0], size=16, weight="normal" if it else "600", fill=INK_SOFT if it else INK, italic=it))
        else:
            lb.append(text(cx, SY + SH / 2 - 2, label[0], size=16, weight="600"))
            lb.append(text(cx, SY + SH / 2 + 16, label[1], size=16, weight="600"))
    for mb in (0, 250, 500, 750, 1000):
        by.append(line(bx(mb), SY + SH, bx(mb), SY + SH + 9, INK_SOFT, sw=1.8))
        lb.append(text(bx(mb), SY + SH + 28, f"{mb} MB" if mb else "0", size=14, fill=INK_SOFT))

    # 1. reading cannot tell them apart
    lb.append(text(40, 262, "1. Just reading cannot tell them apart", size=19, weight="700", anchor="start"))
    for b, who in ((420, "a hole"), (650, "stored zeros")):
        x = bx(b)
        ar.append(arrow(x, 312, x, SY + SH + 3, stroke=INK, sw=2.6, head="ink"))
        lb.append(text(x + 12, 296, f"read byte {b}", size=14, weight="700", anchor="start"))
        by.append(card(x - 84, 316, 168, 44, fill="#ffffff", stroke=INK, sw=2.2, rx=8))
        lb.append(mono(x, 344, "00 00 00 00", size=15, fill=INK))
        lb.append(text(x, 380, f"({who})", size=14, fill=INK_SOFT))
    lb.append(text(W / 2, 412, "Both read as zeros. Is it real data, or nothing at all?", size=17, weight="700", fill=CUT))

    # 2. ask the filesystem
    co.append(line(40, 438, W - 40, 438, "#dcdcdc", sw=1.5))
    lb.append(text(40, 470, "2. Ask the filesystem instead", size=19, weight="700", anchor="start"))
    qy = 490
    co.append(card(40, qy, 262, 78, fill="#ffffff", stroke=INK, sw=2.2, rx=10))
    co.append(text(56, qy + 30, "pparse asks:", size=14, fill=INK_SOFT, anchor="start"))
    co.append(text(56, qy + 52, "“Which parts are", size=16, weight="700", anchor="start"))
    co.append(text(56, qy + 70, "really stored?”", size=16, weight="700", anchor="start"))
    co.append(arrow(306, qy + 39, 344, qy + 39, stroke=INK, sw=2.6, head="ink"))
    co.append(card(348, qy, 136, 78, fill=MACHINE_FILL, stroke=MACHINE_STROKE, sw=2.2, rx=8))
    co.append(icon_box(378, qy + 39))
    co.append(text(396, qy + 44, "Filesystem", size=14, weight="700", anchor="start"))
    co.append(arrow(488, qy + 39, 526, qy + 39, stroke=INK, sw=2.6, head="ink"))
    co.append(card(530, qy, 390, 78, fill="#ffffff", stroke=OK_STROKE, sw=2.2, rx=10))
    co.append(text(546, qy + 28, "Stored: 0 to 250 MB, 600 to 700 MB,", size=16, weight="700", anchor="start"))
    co.append(text(546, qy + 49, "and 850 to 1000 MB.", size=16, weight="700", anchor="start"))
    co.append(text(546, qy + 69, "Everything else is a hole.", size=14, fill=INK_SOFT, anchor="start"))

    # notes
    ny = 596
    co.append(card(40, ny, 440, 98, fill=OK_FILL, stroke=OK_STROKE, sw=1.8, rx=10))
    co.append(text(56, ny + 26, "Why it matters", size=16, weight="700", anchor="start"))
    co.extend(lines(56, ny + 46, ["A parser can tell “never written” from “really zeros”,", "for example in a download that reserved its", "full size first and filled it in over time."], size=14, anchor="start", lead=17))
    co.append(card(500, ny, 420, 98, fill=MACHINE_FILL, stroke=MACHINE_STROKE, sw=1.8, rx=10))
    co.append(text(516, ny + 26, "Safe by design", size=16, weight="700", anchor="start"))
    co.extend(lines(516, ny + 46, ["If the filesystem cannot answer, pparse treats", "the whole file as stored. A failed question", "never makes a parse fail."], size=14, anchor="start", lead=17))
    write(d, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else default_out("09-sparse-files.svg"))
