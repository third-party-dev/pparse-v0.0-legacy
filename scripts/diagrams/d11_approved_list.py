"""D11: names in a saved file are looked up in an approved list; they never run code. See PLAN-diagrams.md.

Run:  python3 d11_approved_list.py [out.svg]
"""

from __future__ import annotations

import sys

from kit import *  # noqa: F401,F403

W, H = 960, 700


def main(out: str) -> None:
    d = Doc(
        W,
        H,
        "Names in a saved file cannot run code",
        "A saved XML file names the codec that made some bytes. pparse looks the name up in an approved list. "
        "A name on the list (gzip) is used. A name that is not (evil-codec) is turned away with an error, and "
        "nothing is imported or run. Parsers come from a fixed list inside pparse, codecs from installed packages.",
        "d11",
    )
    bg, by, ar, lb, co = (d.layer(n) for n in ("background", "bytes", "arrows", "labels", "callouts"))
    bg.append(rect(0, 0, W, H, "#ffffff", "none", sw=0, ident="page"))
    lb.append(text(W / 2, 44, "Names in a saved file cannot run code", size=24, weight="700"))
    lb.append(text(W / 2, 70, "pparse looks every name up in an approved list. A name that is not on the list is turned away.", size=16, fill=INK_SOFT))

    # --- three columns: saved files | the door | outcome ---
    top = 112
    co.append(text(40, top, "A saved file says", size=20, weight="700", anchor="start"))
    co.append(text(372, top, "The registry checks", size=20, weight="700", anchor="start"))
    co.append(text(690, top, "Result", size=20, weight="700", anchor="start"))

    rows = [
        ("state-1.xml", "from your own scan", "gzip", True),
        ("state-2.xml", "from an unknown source", "evil-codec", False),
    ]
    ry, rh, gap = top + 22, 118, 22
    cx, cw = 40, 290
    for k, (fname, origin, name, ok) in enumerate(rows):
        y = ry + k * (rh + gap)
        by.append(card(cx, y, cw, rh, fill="#ffffff", stroke=INK, sw=2.2, rx=10, ident=f"file-{k}"))
        co.append(icon_root(cx + 26, y + 30))
        lb.append(text(cx + 52, y + 28, fname, size=16, weight="700", anchor="start"))
        lb.append(text(cx + 52, y + 48, origin, size=14, fill=INK_SOFT, anchor="start"))
        by.append(rect(cx + 14, y + 66, cw - 28, 38, "#fbfbfb", INK_SOFT, sw=1.4, rx=5))
        lb.append(mono(cx + 24, y + 90, f'recipe="{name}"', size=14, fill=INK, anchor="start"))

    # the door: one tall registry box spanning both rows
    dx, dw = 372, 240
    dy, dh = ry, 2 * rh + gap
    by.append(card(dx, dy, dw, dh, fill=MACHINE_FILL, stroke=MACHINE_STROKE, sw=2.4, rx=8, ident="registry"))
    lb.append(text(dx + dw / 2, dy + 28, "Registry", size=18, weight="700"))
    lb.append(text(dx + dw / 2, dy + 48, "the approved list of codecs", size=14, fill=INK_SOFT))
    names = ["stored", "deflate-raw", "zlib", "gzip", "bzip2", "xz", "lz4", "..."]
    # two columns of list entries
    lx0, ly0, lh = dx + 18, dy + 70, 26
    for n, nm in enumerate(names):
        col, rowi = divmod(n, 4)
        x = lx0 + col * 108
        y = ly0 + rowi * lh
        hit = nm == "gzip"
        by.append(rect(x - 6, y, 100, lh - 4, OK_FILL if hit else "#ffffff", OK_STROKE if hit else "#b8b8b8", sw=1.8 if hit else 1.2, rx=4))
        lb.append(mono(x + 44, y + 16, nm, size=14, fill=INK, anchor="middle"))
    lb.append(text(dx + dw / 2, dy + dh - 46, "Looks the name up.", size=14, fill=INK_SOFT))
    lb.append(text(dx + dw / 2, dy + dh - 26, "Never imports it by name.", size=14, fill=INK_SOFT))

    # arrows in and out, and outcomes
    ox, ow = 690, 230
    for k, (fname, origin, name, ok) in enumerate(rows):
        y = ry + k * (rh + gap)
        my = y + rh / 2
        ar.append(arrow(cx + cw + 4, my, dx - 4, my, stroke=INK, sw=2.6, head="ink"))
        if ok:
            ar.append(arrow(dx + dw + 4, my, ox - 4, my, stroke=INK, sw=2.6, head="ink"))
            by.append(card(ox, y, ow, rh, fill=OK_FILL, stroke=OK_STROKE, sw=2.4, rx=10))
            co.append(icon_check(ox + 28, y + 30))
            lb.append(text(ox + 52, y + 36, "On the list", size=16, weight="700", anchor="start"))
            lb.append(text(ox + 16, y + 68, "gzip is used to decode", size=14, anchor="start"))
            lb.append(text(ox + 16, y + 88, "the bytes it names.", size=14, anchor="start"))
        else:
            ar.append(arrow(dx + dw + 4, my, ox - 4, my, stroke=CUT, sw=2.6, dash="7 5", head="red"))
            by.append(card(ox, y, ow, rh, fill="#fdeceb", stroke=CUT, sw=2.4, rx=10))
            co.append(icon_cross(ox + 28, y + 30))
            lb.append(text(ox + 52, y + 36, "Turned away", size=16, weight="700", anchor="start"))
            lb.append(text(ox + 16, y + 68, "An error is raised. Nothing", size=14, anchor="start"))
            lb.append(text(ox + 16, y + 88, "is imported and nothing", size=14, anchor="start"))
            lb.append(text(ox + 16, y + 108, "is run.", size=14, anchor="start"))

    # --- where the list comes from ---
    sy = ry + 2 * rh + gap + 38
    co.append(line(40, sy - 20, W - 40, sy - 20, "#dcdcdc", sw=1.5))
    co.append(text(40, sy + 8, "Who is allowed on the list", size=20, weight="700", anchor="start"))
    cards = [
        (icon_gear, "Codecs", ["Only codecs that an installed", "package declares. A second", "package cannot take a name", "that is already used."]),
        (icon_box, "Parsers", ["A fixed list written inside", "pparse itself. Nothing in a", "saved file can add to it."]),
        (icon_cross, "Unsafe XML features", ["A file that carries a DTD or", "entity declaration is refused", "as soon as one is seen."]),
    ]
    cwid, cgap = 284, 14
    for k, (ic, head, body) in enumerate(cards):
        x = 40 + k * (cwid + cgap)
        y = sy + 26
        by.append(card(x, y, cwid, 130, fill=MACHINE_FILL, stroke=MACHINE_STROKE, sw=1.8, rx=10))
        if ic is icon_gear:
            co.append(ic(x + 26, y + 26, r=8))
        elif ic is icon_cross:
            co.append(ic(x + 26, y + 26, r=11))
        else:
            co.append(ic(x + 26, y + 26))
        lb.append(text(x + 52, y + 32, head, size=16, weight="700", anchor="start"))
        for i, r in enumerate(body):
            lb.append(text(x + 16, y + 62 + i * 19, r, size=14, anchor="start"))
    lb.append(text(W / 2, sy + 188, "A saved file can only choose from what pparse already trusts. It cannot bring new code with it.", size=14, italic=True))
    d.h = int(sy + 206)
    bg[0] = rect(0, 0, W, d.h, "#ffffff", "none", sw=0, ident="page")
    write(d, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else default_out("11-approved-list.svg"))
