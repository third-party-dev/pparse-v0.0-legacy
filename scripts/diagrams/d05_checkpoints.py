"""D05: checkpoints: jumping into the middle of a compressed stream. See PLAN-diagrams.md.

Run:  python3 d05_checkpoints.py [out.svg]
"""

from __future__ import annotations

import sys

from kit import *  # noqa: F401,F403

W, H = 960, 884
X0, X1 = 150.0, 870.0


TOTAL = 48.0  # MB of decoded data in the example
BM_AT, WANT_A, WANT_B = 24.0, 26.0, 29.0  # nearest bookmark, and the part we want


def fx(mb: float) -> float:
    return X0 + mb / TOTAL * (X1 - X0)


def panel(d, bg, by, ar, lb, y, bookmarks: bool):
    """One panel; y is the top of its heading."""
    cy, dy, sh = y + 30, y + 84, 28.0  # compressed strip top, decoded strip top, strip height
    lb.append(text(40, y + 6, "With bookmarks (one every 8 MB)" if bookmarks else "Without bookmarks", size=20, weight="700", anchor="start"))
    lb.append(text(40, cy + 19, "compressed", size=16, anchor="start", weight="600"))
    lb.append(text(40, dy + 19, "decoded", size=16, anchor="start", weight="600"))
    by.append(rect(X0, cy, X1 - X0, sh, RAW_FILL, RAW_STROKE, sw=2))
    lb.append(text(X1 + 8, cy + 19, "16 MB", size=14, fill=INK_SOFT, anchor="start"))
    lb.append(text(X1 + 8, dy + 19, "48 MB", size=14, fill=INK_SOFT, anchor="start"))
    if bookmarks:
        pieces = [
            (0, BM_AT, "lost", ["skipped, never decoded"]),
            (BM_AT, WANT_A, "work", []),
            (WANT_A, WANT_B, "window", []),
            (WANT_B, TOTAL, "lost", []),
        ]
    else:
        pieces = [
            (0, WANT_A, "work", ["every byte before it has to be decoded"]),
            (WANT_A, WANT_B, "window", []),
            (WANT_B, TOTAL, "lost", ["not needed"]),
        ]
    for a, b, kind, label in pieces:
        fill, stroke, dash = STRIP_STYLE[kind]
        by.append(rect(fx(a), dy, fx(b) - fx(a), sh, fill, stroke, sw=2, dash=dash))
        if label:
            cxm = (fx(a) + fx(b)) / 2
            if kind == "work":
                bw = len(label[0]) * 8.2 + 20
                lb.append(rect(cxm - bw / 2, dy + 3, bw, sh - 6, "#ffffff", "none", sw=0, rx=5))
            lb.append(text(cxm, dy + 19.5, label[0], size=14, fill=INK_SOFT if kind == "lost" else INK, italic=(kind == "lost"), weight="600" if kind == "work" else "normal"))
    below = dy + sh
    lb.append(text(fx(WANT_A) + 6, below + 40, "the part I want", size=14, weight="700", anchor="start"))
    lb.append(text(fx(WANT_A) + 6, below + 58, "26 to 29 MB", size=14, fill=INK_SOFT, anchor="start"))
    if bookmarks:
        for mb in range(0, int(TOTAL), 8):
            hot = mb == BM_AT
            ar.append(line(fx(mb), cy + sh, fx(mb), dy, INK if hot else "#aab2bb", sw=3 if hot else 1.6))
            if hot:
                for yy in (cy + sh, dy):
                    by.append(f'<circle cx="{fx(mb):.1f}" cy="{yy}" r="5.5" fill="{INK}"/>')
        lb.append(text(fx(BM_AT), cy - 8, "the nearest bookmark: 24 MB", size=14, weight="700"))
        # the overhead: catch-up from the bookmark to the part we want
        o = DERIVED_STROKE
        ar.append(path(f"M{fx(BM_AT)},{below + 8} v8 H{fx(WANT_A)} v-8", stroke=o, sw=2.6))
        lb.append(text(fx(WANT_A) - 4, below + 40, "overhead: 2 MB of catch-up", size=14, weight="700", anchor="end", fill=o))
        lb.append(text(fx(WANT_A) - 4, below + 58, "decoded, then thrown away", size=14, fill=INK_SOFT, anchor="end"))
        lb.append(icon_check(X0 + 14, below + 90, 11))
        lb.append(text(X0 + 34, below + 96, "Work: decode 5 MB to read 3 MB (2 MB of it is the overhead).", size=17, weight="700", anchor="start"))
    else:
        ar.append(arrow(X0 + 2, cy + sh + 13, fx(WANT_A) - 4, cy + sh + 13, stroke=DERIVED_STROKE, sw=3.2, head="ink"))
        lb.append(icon_cross(X0 + 14, below + 90, 11))
        lb.append(text(X0 + 34, below + 96, "Work: decode 29 MB from the start to read 3 MB.", size=17, weight="700", anchor="start"))


def main(out: str) -> None:
    d = Doc(
        W,
        H,
        "Checkpoints: jumping into the middle of a compressed stream",
        "Without bookmarks, reading 26 to 29 MB of decompressed data means decoding all 29 MB from the start. "
        "With a bookmark every 8 MB, pparse jumps to the bookmark at 24 MB and decodes 5 MB, of which 2 MB is catch-up overhead. A bookmark stores "
        "a compressed position, a decoded position, the 32 KB of context before it, and a fingerprint.",
        "d05",
    )
    bg, by, ar, lb, co = (d.layer(n) for n in ("background", "bytes", "arrows", "labels", "callouts"))
    bg.append(rect(0, 0, W, H, "#ffffff", "none", sw=0, ident="page"))
    lb.append(text(W / 2, 44, "Bookmarks: reading the middle of compressed data", size=24, weight="700"))
    lb.append(text(W / 2, 70, "You want 3 MB from the middle of a 48 MB decoded file. How much work is that?", size=16, fill=INK_SOFT))

    panel(d, bg, by, ar, lb, 108, bookmarks=False)
    co.append(line(40, 334, W - 40, 334, "#dcdcdc", sw=1.5))
    panel(d, bg, by, ar, lb, 360, bookmarks=True)

    # what one bookmark remembers
    y = 618
    co.append(line(40, y - 16, W - 40, y - 16, "#dcdcdc", sw=1.5))
    co.append(text(40, y + 12, "What one bookmark remembers", size=19, weight="700", anchor="start"))
    fields = [
        ("Where it is in the", "compressed file", "(a bit position)"),
        ("Where that lands in", "the decoded data", "(a byte count)"),
        ("The 32 KB of decoded", "data just before it", "(the decoder needs it)"),
        ("A fingerprint, to check", "the jump landed", "in the right place"),
    ]
    for i, (a, b, c) in enumerate(fields):
        x = 40 + i * 223
        co.append(card(x, y + 28, 208, 74, fill="#ffffff", stroke=INK_SOFT, sw=1.8, rx=10))
        co.append(f'<circle cx="{x + 20}" cy="{y + 48}" r="11" fill="{INK}"/>')
        co.append(text(x + 20, y + 53, str(i + 1), size=14, weight="700", fill="#fff"))
        co.append(text(x + 38, y + 53, a, size=14, anchor="start", weight="600"))
        co.append(text(x + 14, y + 72, b, size=14, anchor="start", weight="600"))
        co.append(text(x + 14, y + 90, c, size=14, anchor="start", fill=INK_SOFT))

    # where bookmarks come from
    y = 760
    co.append(text(40, y, "Where bookmarks come from", size=19, weight="700", anchor="start"))
    cards = [
        ("Kept in memory", ["pparse copies the decoder every", "8 MB as it works. Fast, but they", "are gone when the program ends."]),
        ("Saved with the case file", ["For gzip, zlib and deflate. A later", "session can jump straight into", "the middle."]),
        ("Free: bzip2 and xz", ["These decode block by block, so", "the start of every block is already", "a bookmark."]),
    ]
    for i, (head, rows) in enumerate(cards):
        x = 40 + i * 300
        co.append(card(x, y + 14, 285, 92, fill=MACHINE_FILL, stroke=MACHINE_STROKE, sw=1.8, rx=10))
        co.append(text(x + 14, y + 38, head, size=16, weight="700", anchor="start"))
        co.extend(lines(x + 14, y + 58, rows, size=14, fill=INK, anchor="start", lead=18))

    write(d, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else default_out("05-checkpoints.svg"))
