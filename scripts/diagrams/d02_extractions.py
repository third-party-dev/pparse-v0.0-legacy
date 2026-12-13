"""D02: extractions and provenance: envelopes with postmarks. See PLAN-diagrams.md.

Run:  python3 d02_extractions.py [out.svg]
"""

from __future__ import annotations

import sys

from kit import *  # noqa: F401,F403

W, H = 960, 740

# (depth, name, kind, headline, detail)
ROWS = [
    (0, "photos.tar.gz", "root", "Root: handed to us", "A file, web address or memory buffer given to pparse."),
    (1, "photos.tar", "derived", "Derived: computed", "The gzip codec applied to the whole file above."),
    (2, "notes.txt", "slice", "Slice: a section of the parent", "Bytes 512 to 1023 of the tar. No copy, no decoding."),
    (2, "photos.zip", "slice", "Slice: a section of the parent", "Bytes 1536 to 48127 of the tar."),
    (3, "cat.jpg", "derived", "Derived: computed", "Deflate applied to a section of photos.zip."),
    (3, "dog.jpg", "slice", "Slice: a section of the parent", "Stored uncompressed, so just a section of photos.zip."),
]
Y0, STEP, BH = 108.0, 62.0, 46.0
BW = 230.0
DESC_X = 520.0


def stamp(cx, cy, kind):
    """A round postmark with an icon for how the bytes arrived."""
    fills = {"root": (RAW_FILL, RAW_STROKE), "slice": ("#ffffff", RAW_STROKE), "derived": (DERIVED_FILL, DERIVED_STROKE), "file": (MACHINE_FILL, MACHINE_STROKE)}
    f, s = fills[kind]
    icon = {"root": icon_root(cx, cy, RAW_STROKE), "slice": icon_slice(cx, cy), "derived": icon_gear(cx, cy), "file": icon_link(cx, cy)}[kind]
    return f'<circle cx="{cx}" cy="{cy}" r="21" fill="{f}" stroke="{s}" stroke-width="2.4" stroke-dasharray="4 3"/>' + icon


def main(out: str) -> None:
    d = Doc(
        W,
        H,
        "Every piece of data knows where its bytes came from",
        "An extraction tree for photos.tar.gz. Each extraction is an envelope with a postmark (provenance) saying "
        "how its bytes arrived: Root, Slice, Derived, or File. A group treats companion files as one unit.",
        "d02",
    )
    bg, by, ar, lb, co = (d.layer(n) for n in ("background", "bytes", "arrows", "labels", "callouts"))
    bg.append(rect(0, 0, W, H, "#ffffff", "none", sw=0, ident="page"))
    lb.append(text(W / 2, 44, "Every piece of data knows where its bytes came from", size=24, weight="700"))
    lb.append(text(W / 2, 70, "Each piece is an envelope (Extraction). Its postmark (provenance) says how its bytes arrived.", size=16, fill=INK_SOFT))

    boxes = []
    for i, (depth, name, kind, head, detail) in enumerate(ROWS):
        y = Y0 + i * STEP
        x = 40 + depth * 46
        boxes.append((x, y, depth))
        by.append(card(x, y, BW, BH, rx=10, sw=2.2, ident=f"env-{name}"))
        by.append(icon_envelope(x + 26, y + BH / 2))
        lb.append(text(x + 50, y + BH / 2 + 6, name, size=17, weight="700", anchor="start"))
        # postmark, leader line, explanation
        ar.append(line(x + BW + 8, y + BH / 2, DESC_X - 30, y + BH / 2, "#c4c4c4", sw=1.6, dash="2 5"))
        co.append(stamp(DESC_X, y + BH / 2, kind))
        lb.append(text(DESC_X + 34, y + BH / 2 - 3, head, size=16, weight="700", anchor="start"))
        lb.append(text(DESC_X + 34, y + BH / 2 + 17, detail, size=14, fill=INK_SOFT, anchor="start"))

    # tree lines: parent -> child, elbow
    def parent_of(i):
        depth = ROWS[i][0]
        for j in range(i - 1, -1, -1):
            if ROWS[j][0] == depth - 1:
                return j
        return None

    for i in range(1, len(ROWS)):
        j = parent_of(i)
        px, py, _ = boxes[j]
        cx_, cy_, _ = boxes[i]
        x_trunk = px + 22
        ar.append(path(f"M{x_trunk},{py + BH} V{cy_ + BH / 2} H{cx_}", stroke=INK_SOFT, sw=2))

    # bottom panel: File and Group
    py = 512
    co.append(rect(40, py, 880, 164, "#fafafa", "#c4c4c4", sw=1.5, rx=12, dash="6 4"))
    co.append(text(60, py + 30, "Postmarks also cross file boundaries", size=17, weight="700", anchor="start"))
    # File example
    bx1, bx2, by_ = 60, 420, py + 52
    co.append(card(bx1, by_, 270, 46, rx=10, sw=2.2))
    co.append(icon_envelope(bx1 + 26, by_ + 23))
    co.append(text(bx1 + 50, by_ + 28, "model.safetensors.index.json", size=14, weight="700", anchor="start"))
    co.append(card(bx2, by_, 270, 46, rx=10, sw=2.2))
    co.append(icon_envelope(bx2 + 26, by_ + 23))
    co.append(text(bx2 + 50, by_ + 28, "model-00001.safetensors", size=14, weight="700", anchor="start"))
    co.append(arrow(bx1 + 274, by_ + 23, bx2 - 3, by_ + 23, stroke=INK_SOFT, sw=2.2))
    co.append(stamp((bx1 + 270 + bx2) / 2 - 8, by_ + 23, "file"))
    co.append(text(60, py + 128, "File: the bytes live in a separate file that a parser found and opened.", size=14, fill=INK_SOFT, anchor="start"))
    co.append(text(60, py + 148, "Group: companion files that belong together, such as an index and its shards, handled as one unit.", size=14, fill=INK_SOFT, anchor="start"))

    lb.append(text(W / 2, 706, "Because every piece records how its bytes arrived, pparse can rebuild any of them from its parent,", size=14, italic=True))
    lb.append(text(W / 2, 726, "without running a parser again.", size=14, italic=True))

    write(d, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else default_out("02-extractions.svg"))
