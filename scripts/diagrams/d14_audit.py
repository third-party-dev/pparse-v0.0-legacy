"""D14: the audit walks a result and flags what saving would lose. See PLAN-diagrams.md.

For people who write parsers. The audit inspects one tree; it does not compare two trees. The names in the
failing example (header, records, sneaky, orphan.json) are illustrative, modelled on tests/unit/test_audit.py.

Run:  python3 d14_audit.py [out.svg]
"""

from __future__ import annotations

import sys

from kit import *  # noqa: F401,F403

W = 960
NH = 42


def tree(by, lb, ar, co, x, y, flags, linked):
    """A small result tree in a box. ``flags`` marks nodes (1, 2, 3 = problems). ``linked``: nested file is inside the tree."""
    bw = 360
    box_h = 178 if not linked else 178 + 44
    by.append(card(x, y, bw, box_h if linked else 178, fill="#fbfbfb", stroke=OK_STROKE if not flags else INK_SOFT, sw=1.8, rx=10, dash="6 4" if False else None))
    lb.append(text(x + 14, y + 20, "the result tree", size=14, fill=INK_SOFT, anchor="start", italic=True))
    kids = [("header", "dictionary"), ("records", "list"), ("inner", "another node")]
    rx_, kx = x + 16, x + 200
    ry = y + 56 + NH
    # root
    by.append(rect(rx_, y + 66 + 28, 128, NH, OK_FILL, OK_STROKE, sw=2.2, rx=8))
    lb.append(text(rx_ + 12, y + 66 + 28 + 18, "root", size=16, weight="700", anchor="start"))
    lb.append(text(rx_ + 12, y + 66 + 28 + 35, "bytes 0 to 900", size=14, fill=INK_SOFT, anchor="start"))
    ys = [y + 30 + k * 48 for k in range(3)]
    trunk = x + 174
    ar.append(line(rx_ + 128, y + 66 + 28 + NH / 2, trunk, y + 66 + 28 + NH / 2, INK_SOFT, sw=2))
    ar.append(line(trunk, ys[0] + NH / 2, trunk, ys[2] + NH / 2, INK_SOFT, sw=2))
    for k, ((name, what), yy) in enumerate(zip(kids, ys)):
        ar.append(line(trunk, yy + NH / 2, kx, yy + NH / 2, INK_SOFT, sw=2))
        bad = flags and (k + 1) in flags
        fill, stroke, dash = (OK_FILL, OK_STROKE, None)
        by.append(rect(kx, yy, 144, NH, "#fdeceb" if bad else fill, CUT if bad else stroke, sw=2.4 if bad else 2.2, rx=8, dash=dash))
        lb.append(text(kx + 12, yy + 18, name, size=16, weight="700", anchor="start"))
        lb.append(text(kx + 12, yy + 35, what, size=14, fill=INK_SOFT, anchor="start"))
        if bad:
            co.append(badge(kx + 144, yy, k + 1, r=12, fill=CUT))
    return ys


def finding_cards(by, lb, co, x, y):
    items = [
        (1, "A value that can't be saved", "header holds a live object, not plain data"),
        (2, "A field that would be dropped", "records has an undeclared field, sneaky"),
        (3, "A result outside the tree", "its file, orphan.json, is not linked in"),
    ]
    for k, (n, head, sub) in enumerate(items):
        yy = y + k * 68
        by.append(card(x, yy, 330, 60, fill="#fdeceb", stroke=CUT, sw=2, rx=10))
        co.append(badge(x + 24, yy + 30, n, r=12, fill=CUT))
        lb.append(text(x + 46, yy + 25, head, size=16, weight="700", anchor="start"))
        lb.append(text(x + 46, yy + 46, sub, size=14, fill=INK_SOFT, anchor="start"))


def main(out: str) -> None:
    d = Doc(
        960,
        760,
        "The audit: will a saved result come back whole?",
        "For people who write parsers. The audit walks a result tree and reports anything that saving would lose. "
        "A clean result has no findings. A faulty one is flagged for three kinds of problem: a value that cannot "
        "be saved, a field that would be silently dropped, and a result that points at something outside the tree.",
        "d14",
    )
    bg, by, ar, lb, co = (d.layer(n) for n in ("background", "bytes", "arrows", "labels", "callouts"))
    bg.append(rect(0, 0, W, 760, "#ffffff", "none", sw=0, ident="page"))
    lb.append(text(W / 2, 44, "The audit: will a saved result come back whole?", size=24, weight="700"))
    lb.append(text(W / 2, 70, "For people who write parsers. The audit walks a result and flags what saving would lose.", size=16, fill=INK_SOFT))

    mx, mw = 440, 118

    def machine(y, h):
        by.append(card(mx, y, mw, h, fill=MACHINE_FILL, stroke=MACHINE_STROKE, sw=2.4, rx=8))
        lb.append(text(mx + mw / 2, y + h / 2 - 2, "audit", size=18, weight="700"))
        lb.append(text(mx + mw / 2, y + h / 2 + 18, "walks the tree", size=14, fill=INK_SOFT))

    # --- panel A: clean ---
    ay = 112
    co.append(text(40, ay, "A clean result", size=20, weight="700", anchor="start"))
    ty = ay + 20
    tree(by, lb, ar, co, 40, ty, flags=None, linked=True)
    # the nested file inside the box
    fy = ty + 178 + 10
    by.append(rect(240, fy, 144, 30, RAW_FILL, RAW_STROKE, sw=2, rx=6))
    lb.append(text(252, fy + 20, "nested.json", size=14, anchor="start", weight="600"))
    ar.append(line(272, ty + 30 + 2 * 48 + NH, 272, fy, INK_SOFT, sw=1.6, dash="3 3"))
    machine(ty + 52, 90)
    ar.append(arrow(404, ty + 97, mx - 3, ty + 97, stroke=INK, sw=2.6, head="ink"))
    ar.append(arrow(mx + mw + 3, ty + 97, 604, ty + 97, stroke=INK, sw=2.6, head="ink"))
    by.append(card(610, ty + 52, 310, 90, fill=OK_FILL, stroke=OK_STROKE, sw=2.4, rx=10))
    co.append(icon_check(642, ty + 97, r=14))
    lb.append(text(668, ty + 92, "No findings", size=18, weight="700", anchor="start"))
    lb.append(text(668, ty + 113, "Saving and loading it back", size=14, anchor="start", fill=INK_SOFT))
    lb.append(text(668, ty + 131, "will not lose anything.", size=14, anchor="start", fill=INK_SOFT))

    # --- panel B: three problems ---
    sy = ty + 178 + 44 + 52
    co.append(line(40, sy - 24, W - 40, sy - 24, "#dcdcdc", sw=1.5))
    co.append(text(40, sy + 4, "The same result with three problems", size=20, weight="700", anchor="start"))
    ty2 = sy + 24
    ys = tree(by, lb, ar, co, 40, ty2, flags=(1, 2), linked=False)
    # the nested file lies outside the box, joined by a thin line that crosses its edge
    fy2 = ty2 + 178 + 22
    by.append(rect(240, fy2, 144, 30, LOST_FILL, CUT, sw=2, rx=6, dash="6 4"))
    lb.append(text(252, fy2 + 20, "orphan.json", size=14, anchor="start", weight="600", fill=INK_SOFT))
    ar.append(line(272, ys[2] + NH, 272, fy2, CUT, sw=1.8, dash="3 3"))
    co.append(badge(240 + 144, fy2 + 2, 3, r=12, fill=CUT))
    machine(ty2 + 38, 90)
    ar.append(arrow(404, ty2 + 83, mx - 3, ty2 + 83, stroke=INK, sw=2.6, head="ink"))
    ar.append(arrow(mx + mw + 3, ty2 + 83, 590, ty2 + 83, stroke=INK, sw=2.6, head="ink"))
    finding_cards(by, lb, co, 590, ty2 + 4)
    endy = ty2 + 178 + 22 + 30 + 30
    lb.append(text(W / 2, endy, "Fix each finding in the parser, run the audit again, and keep going until it says nothing.", size=14, italic=True))
    d.h = int(endy + 22)
    bg[0] = rect(0, 0, W, d.h, "#ffffff", "none", sw=0, ident="page")
    write(d, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else default_out("14-audit.svg"))
