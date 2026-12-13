"""D07: recovering data from inside a truncated file (PLAN-diagrams.md).

Run:  python3 d07_truncated_nested.py [out.svg]
"""

from __future__ import annotations

import sys
from pathlib import Path

from kit import *  # noqa: F401,F403

W, H = 960, 690
X0, X1 = 170.0, 930.0  # strips span this width
BH = 50.0  # strip height
ROWS = [92.0, 218.0, 344.0, 470.0]
AMP = 6.0


def fx(f: float) -> float:
    return X0 + f * (X1 - X0)


# A strip is a list of pieces (a, b, kind, label); kinds: raw, ok, part, lost. The first lost piece
# after a non-lost piece is where the file is torn.
GZ = [(0.0, 0.70, "raw", ["photos.tar.gz", "the only file we were given"]), (0.70, 1.0, "lost", ["never", "arrived"])]
TAR = [
    (0.0, 0.18, "ok", ["notes.txt"]),
    (0.18, 0.60, "part", ["photos.zip", "(first part only)"]),
    (0.60, 0.80, "lost", ["rest of", "photos.zip"]),
    (0.80, 1.0, "lost", ["anything after:", "unknown"]),
]
ZIP = [
    (0.0, 0.30, "ok", ["cat.jpg"]),
    (0.30, 0.677, "part", ["dog.jpg", "(first part only)"]),
    (0.677, 0.80, "lost", ["rest"]),
    (0.80, 1.0, "lost", ["zip index", "(table of contents)"]),
]
JPG = [(0.0, 0.754, "part", ["the first part of dog.jpg's data"]), (0.754, 1.0, "lost", ["lost"])]
STRIPS = [GZ, TAR, ZIP, JPG]

STYLE = {
    "raw": (RAW_FILL, RAW_STROKE, None),
    "ok": (OK_FILL, OK_STROKE, None),
    "part": ("url(#hatch-part)", OK_STROKE, None),
    "lost": (LOST_FILL, LOST_STROKE, "6 4"),
}


def cut_of(pieces) -> float:
    for (a, b, k, _), nxt in zip(pieces, pieces[1:]):
        if k != "lost" and nxt[2] == "lost":
            return nxt[0]
    raise ValueError("strip has no tear")


def strip(out_bytes, out_labels, y, pieces, ident):
    for n, (a, b, kind, label) in enumerate(pieces):
        fill, stroke, dash = STYLE[kind]
        xa, xb = fx(a), fx(b)
        prev_kind = pieces[n - 1][2] if n else None
        next_kind = pieces[n + 1][2] if n + 1 < len(pieces) else None
        left = [(xa, y), (xa, y + BH)]
        right = [(xb, y), (xb, y + BH)]
        if kind != "lost" and next_kind == "lost":
            right = torn_edge(xb, y, BH, AMP)
        if kind == "lost" and prev_kind not in (None, "lost"):
            left = torn_edge(xa, y, BH, AMP)
        pts = [left[0], *right, left[1]] if len(left) == 2 and len(right) == 2 else None
        if pts is None:
            top_l = left[0]
            pts = [top_l] + right + ([(left[1][0], left[1][1])] if len(left) == 2 else list(reversed(left)))
            if len(left) > 2:  # torn left edge: walk up the jagged side
                pts = [(xb, y)] + right[1:] + list(reversed(left))
                pts = [right[0]] + right[1:] + list(reversed(left))
        out_bytes.append(poly(pts, fill, stroke, sw=2, dash=dash, ident=f"{ident}-{n}-{kind}"))
        # label in the part that is actually drawn wide enough
        cx = (xa + xb) / 2 + (AMP / 2 if kind == "lost" and prev_kind not in (None, "lost") else 0)
        cy = y + BH / 2
        col = INK_SOFT if kind == "lost" else INK
        if kind == "part":  # plain backing so hatch lines do not run through the words
            bw = max(len(t) for t in label) * 8.6 + 20
            bh = 22 * len(label) + 6
            out_labels.append(rect(cx - bw / 2, cy - bh / 2 - (1 if len(label) > 1 else 0), bw, bh, "#ffffff", "none", sw=0, rx=6))
        if len(label) == 1:
            out_labels.append(text(cx, cy + 5, label[0], size=16, weight="600", fill=col, italic=(kind == "lost")))
        else:
            out_labels.append(text(cx, cy - 3, label[0], size=16, weight="600" if kind != "lost" else "normal", fill=col, italic=(kind == "lost")))
            out_labels.append(text(cx, cy + 15, label[1], size=14, fill=INK_SOFT, italic=(kind == "lost")))


def main(path: Path) -> None:
    d = Doc(
        W,
        H,
        "Recovering data from inside a truncated file",
        "A tar.gz file cut off part-way. pparse unpacks the gzip layer as far as the data goes, finds the entries in "
        "the tar, reads the zip inside it from the front without its index, and keeps the first part of the cut-off "
        "picture inside the zip.",
        "d07",
    )
    bg, by, ar, lb, co = (d.layer(n) for n in ("background", "bytes", "arrows", "labels", "callouts"))

    bg.append(rect(0, 0, W, H, "#ffffff", "none", sw=0, ident="page"))
    lb.append(text(W / 2, 44, "A cut-off file still gives back everything before the cut", size=24, weight="700"))

    cuts = []
    for i, (y, pieces) in enumerate(zip(ROWS, STRIPS)):
        strip(by, lb, y, pieces, f"strip{i+1}")
        cuts.append(fx(cut_of(pieces)) + AMP / 2)

    # layer names on the left
    names = [("gzip", "compressed"), ("tar", "a bundle of files"), ("zip", "another bundle"), ("picture", "dog.jpg")]
    for i, (y, (n1, n2)) in enumerate(zip(ROWS, names)):
        lb.append(f'<circle cx="34" cy="{y + BH/2:.1f}" r="13" fill="{INK}"/>')
        lb.append(text(34, y + BH / 2 + 5.5, str(i + 1), size=16, weight="700", fill="#fff"))
        lb.append(text(58, y + BH / 2 - 1, n1, size=16, weight="700", anchor="start"))
        lb.append(text(58, y + BH / 2 + 17, n2, size=14, fill=INK_SOFT, anchor="start"))

    # connectors between layers: (parent range) -> whole child strip
    links = [
        ((0.0, 1.0), "gzip: undo the compression", "gear"),
        ((0.18, 0.80), "slice out the photos.zip entry", "slice"),
        ((0.30, 0.80), "slice out the dog.jpg entry", "slice"),
    ]
    for i, ((pa, pb), label, kind) in enumerate(links):
        ytop, ybot = ROWS[i] + BH, ROWS[i + 1]
        ar.append(
            poly([(fx(pa), ytop), (fx(pb), ytop), (X1, ybot), (X0, ybot)], LINK_FILL, LINK_STROKE, sw=1.5, ident=f"link{i+1}")
        )
        ar.append(line(cuts[i], ytop, cuts[i + 1], ybot, CUT, sw=2.5, dash="7 5"))
        # pill sits left of the cut line, centred in the gap
        mid_cut = (cuts[i] + cuts[i + 1]) / 2
        pw = 40 + 7.6 * len(label)
        px = mid_cut - 14 - pw
        py = (ytop + ybot) / 2 - 14
        orange = kind == "gear"
        ar.append(
            rect(px, py, pw, 28, DERIVED_FILL if orange else "#ffffff", DERIVED_STROKE if orange else RAW_STROKE, sw=2, rx=14, ident=f"pill{i+1}")
        )
        ar.append(icon_gear(px + 20, py + 14) if orange else icon_slice(px + 22, py + 14))
        lb.append(text(px + 36, py + 19.5, label, size=14, anchor="start"))

    # label for the cut line, first connector
    lb.append(text(cuts[0] + 12, ROWS[0] + BH + 18, "the cut", size=14, weight="700", fill=CUT, anchor="start"))

    # summary
    sy = 548
    co.append(line(40, sy - 14, W - 40, sy - 14, "#dcdcdc", sw=1.5))
    cols = [
        (40, icon_check, "Recovered whole", ["notes.txt and cat.jpg,", "ready to open."]),
        (350, icon_part, "Recovered in part", ["photos.zip and dog.jpg:", "everything before the cut."]),
        (660, icon_cross, "Lost", ["whatever came after the cut,", "and the zip's index."]),
    ]
    for x, icon, head, rows in cols:
        co.append(icon(x + 12, sy + 16))
        co.append(text(x + 34, sy + 22, head, size=16, weight="700", anchor="start"))
        co.extend(lines(x + 34, sy + 44, rows, size=14, fill=INK_SOFT, anchor="start"))
    co.append(
        text(
            W / 2,
            sy + 108,
            "Most zip tools start from the index at the end of the file. pparse reads from the front, so it does not need it.",
            size=14,
            fill=INK,
            italic=True,
        )
    )
    co.append(text(W / 2, sy + 130, "Bar lengths are not to scale: each bar is drawn full width to show its own contents.", size=14, fill=INK_SOFT))

    path.write_text(d.render())
    print(f"wrote {path}")


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[2] / "docs" / "diagrams" / "07-truncated-nested.svg"
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
