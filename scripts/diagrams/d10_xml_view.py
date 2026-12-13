"""D10: a saved parse is an XML file any viewer can browse. See PLAN-diagrams.md.

Run:  python3 d10_xml_view.py [out.svg]
"""

from __future__ import annotations

import sys

from kit import *  # noqa: F401,F403

W, H = 960, 880
MW = 8.43  # width of one character of 14 px mono text


def main(out: str) -> None:
    d = Doc(
        W,
        H,
        "A saved result is an XML file you can browse",
        "A file is parsed into a tree of nodes, and the tree is saved as an XML document. The document is an "
        "index, not a copy: it holds positions and small values. A mock XML viewer shows collapsed branches and a "
        "search box, and an excerpt of the XML marks a node, a loaded value, where a node's bytes live, and a node "
        "that is not loaded.",
        "d10",
    )
    bg, by, ar, lb, co = (d.layer(n) for n in ("background", "bytes", "arrows", "labels", "callouts"))
    bg.append(rect(0, 0, W, H, "#ffffff", "none", sw=0, ident="page"))
    lb.append(text(W / 2, 44, "A saved result is an XML file you can browse", size=24, weight="700"))
    lb.append(text(W / 2, 70, "The file is an index into your data, not a copy of it, so ordinary XML tools can search it.", size=16, fill=INK_SOFT))

    # --- flow: file -> parse -> tree -> save -> xml ---
    fy, fh = 104, 70
    cy = fy + fh / 2
    items = [
        ("file", 40, 150, "photo.json", "62 bytes", "raw"),
        ("parse", 226, 90, "parse", None, "machine"),
        ("tree", 352, 180, "tree of nodes", "in memory", "ok"),
        ("save", 568, 100, "save_xml", None, "machine"),
        ("xml", 704, 216, "state.xml.gz", "an index, not a copy", "doc"),
    ]
    for key, x, w, title, sub, kind in items:
        if kind == "machine":
            by.append(card(x, fy + 10, w, fh - 20, fill=MACHINE_FILL, stroke=MACHINE_STROKE, sw=2.2, rx=8, ident=f"flow-{key}"))
            lb.append(text(x + w / 2, cy + 6, title, size=16, weight="700"))
            continue
        fill, stroke = {"raw": (RAW_FILL, RAW_STROKE), "ok": (OK_FILL, OK_STROKE), "doc": ("#ffffff", INK)}[kind]
        by.append(card(x, fy, w, fh, fill=fill, stroke=stroke, sw=2.4, rx=10, ident=f"flow-{key}"))
        lb.append(text(x + 52, cy - 4, title, size=16, weight="700", anchor="start"))
        lb.append(text(x + 52, cy + 18, sub, size=14, fill=INK_SOFT, anchor="start"))
        icon = {"raw": icon_root, "ok": icon_tree, "doc": icon_root}[kind]
        co.append(icon(x + 28, cy))
    for a, b in ((190, 226), (316, 352), (532, 568), (668, 704)):
        ar.append(arrow(a + 3, cy, b - 3, cy, stroke=INK, sw=2.6, head="ink"))

    # --- the viewer mock ---
    vy = 236
    co.append(text(40, vy, "Open it in any XML viewer", size=20, weight="700", anchor="start"))
    wx, wy, ww, wh = 40, vy + 20, 540, 286
    by.append(card(wx, wy, ww, wh, fill="#ffffff", stroke=MACHINE_STROKE, sw=2.2, rx=8, ident="viewer"))
    by.append(rect(wx, wy, ww, 32, MACHINE_FILL, MACHINE_STROKE, sw=2.2, rx=8))
    by.append(rect(wx + 1, wy + 20, ww - 2, 12, MACHINE_FILL, "none", sw=0))
    for k in range(3):
        by.append(f'<circle cx="{wx + 20 + 18 * k}" cy="{wy + 16}" r="5" fill="#ffffff" stroke="{MACHINE_STROKE}" stroke-width="1.6"/>')
    lb.append(text(wx + ww / 2 + 20, wy + 21, "state.xml.gz  -  an XML viewer", size=14, fill=INK_SOFT))
    # search box
    sy = wy + 44
    by.append(rect(wx + 14, sy, 300, 30, "#ffffff", MACHINE_STROKE, sw=1.8, rx=15, ident="viewer-search"))
    co.append(f'<circle cx="{wx + 34}" cy="{sy + 14}" r="5.5" fill="none" stroke="{INK_SOFT}" stroke-width="2"/>'
              f'<path d="M{wx + 38},{sy + 18} l6,6" stroke="{INK_SOFT}" stroke-width="2" stroke-linecap="round"/>')
    lb.append(text(wx + 54, sy + 20, "tags", size=16, anchor="start"))
    lb.append(text(wx + 300, sy + 20, "1 match", size=14, fill=INK_SOFT, anchor="end"))
    # rows: (indent, chevron: None | True | False, label, kind)
    rows = [
        (0, True, "pparse", ""),
        (1, False, "extraction e0  ·  photo.json", ""),
        (1, True, "results", ""),
        (2, True, "node n0  ·  bytes 0 to 62", ""),
        (3, None, "width  =  640", "ok"),
        (3, False, "tags  ·  node n2  ·  not loaded yet", "hit"),
        (3, False, "meta  ·  node n3  ·  bytes 51 to 61", ""),
    ]
    ry0, rh = sy + 46, 28
    for n, (ind, chev, label, kind) in enumerate(rows):
        y = ry0 + n * rh
        x = wx + 18 + ind * 24
        if kind == "hit":
            by.append(rect(wx + 8, y - 2, ww - 16, rh - 2, WINDOW_FILL, WINDOW_STROKE, sw=1.6, rx=4))
        if chev is not None:
            co.append(chevron(x + 6, y + rh / 2 - 2, chev))
        lb.append(text(x + 20, y + 18, label, size=16, anchor="start", fill=INK_SOFT if kind == "hit" else INK,
                       italic=(kind == "hit")))
    # notes on the viewer, right of the window
    nx = 612
    notes = [
        (wy + 62, "Search box", "Type a name to jump to it,", "wherever it sits in the tree."),
        (wy + 140, "Closed branch", "Click the right-pointing triangle", "to open it."),
        (wy + 218, "Open branch", "A down-pointing triangle: its children", "are listed below, one step in."),
    ]
    for y, head, l1, l2 in notes:
        lb.append(text(nx, y, head, size=16, weight="700", anchor="start"))
        lb.append(text(nx, y + 22, l1, size=14, fill=INK_SOFT, anchor="start"))
        lb.append(text(nx, y + 40, l2, size=14, fill=INK_SOFT, anchor="start"))

    # --- the excerpt ---
    ey = wy + wh + 44
    co.append(line(40, ey - 28, W - 40, ey - 28, "#dcdcdc", sw=1.5))
    co.append(text(40, ey, "What is inside the file", size=20, weight="700", anchor="start"))
    co.append(text(40, ey + 22, "A trimmed excerpt. Only the markers 1 to 4 are explained.", size=14, fill=INK_SOFT, anchor="start"))
    bx, by0, bw = 40, ey + 40, 500
    lh = 24
    code = [
        (0, '<node id="n0" offset="0" length="62">', None),
        (1, '<value type="map">', None),
        (2, '<entry name="width" type="int">640</entry>', "loaded"),
        (2, '<entry name="tags" type="node">', None),
        (3, '<node id="n2" offset="24" length="16">', "where"),
        (4, '<init pos="24" start="24" ... />', "unloaded"),
        (3, "</node>", None),
        (2, "</entry>", None),
        (1, "...", None),
    ]
    bh = len(code) * lh + 20
    by.append(card(bx, by0, bw, bh, fill="#fbfbfb", stroke=INK_SOFT, sw=1.8, rx=8, ident="excerpt"))
    for n, (ind, s, kind) in enumerate(code):
        y = by0 + 12 + n * lh
        x = bx + 44 + ind * 2 * MW
        if kind == "loaded":
            by.append(rect(x - 4, y, len(s) * MW + 8, lh - 2, OK_FILL, OK_STROKE, sw=1.4, rx=3))
        elif kind == "unloaded":
            by.append(rect(x - 4, y, len(s) * MW + 8, lh - 2, LOST_FILL, LOST_STROKE, sw=1.4, rx=3, dash="5 3"))
        elif kind == "where":
            i = s.index("offset")
            j = len(s) - 1
            by.append(rect(x + i * MW - 4, y, (j - i) * MW + 4, lh - 2, WINDOW_FILL, WINDOW_STROKE, sw=1.4, rx=3))
        lb.append(mono(x, y + 17, s, size=14, fill=INK, anchor="start"))
    # the notes list sits right of the box; the same numbers mark the code lines in the left margin
    notes = [
        (0, 1, "One node", "A piece of the result tree."),
        (2, 2, "A loaded value", "The number 640 is stored right here."),
        (4, 3, "Where its bytes live", "Bytes 24 to 40 of photo.json."),
        (5, 4, "Not loaded yet", "No value inside. The init part says how to parse it when someone asks."),
    ]
    mx = bx + bw + 40
    ny0 = by0 + 6
    spacing = (bh - 12) / 4
    for k, (row, n, head, body) in enumerate(notes):
        ny = ny0 + k * spacing
        co.append(badge(mx, ny + 12, n))
        lb.append(text(mx + 24, ny + 17, head, size=16, weight="700", anchor="start"))
        # wrap body into lines of at most 30 characters
        words, cur, rows_ = body.split(), "", []
        for w_ in words:
            if len(cur) + len(w_) + 1 > 36 and cur:
                rows_.append(cur)
                cur = w_
            else:
                cur = (cur + " " + w_).strip()
        rows_.append(cur)
        for i, r in enumerate(rows_):
            lb.append(text(mx + 24, ny + 37 + i * 18, r, size=14, fill=INK_SOFT, anchor="start"))
        # a short pointer from the marker back to the matching line is drawn as a dotted line above
    # numbered markers also on the code lines (left margin outside the box would be crowded: use the right edge)
    for row, n, head, body in notes:
        y = by0 + 12 + row * lh + lh / 2 - 1
        co.append(badge(bx + 20, y, n, r=11))
    lb.append(text(W / 2, by0 + bh + 38, "Big data stays in photo.json. The XML records where it is, so it is read only when someone asks.", size=14, italic=True))
    d.h = int(by0 + bh + 56)
    bg[0] = rect(0, 0, W, d.h, "#ffffff", "none", sw=0, ident="page")
    write(d, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else default_out("10-xml-view.svg"))
