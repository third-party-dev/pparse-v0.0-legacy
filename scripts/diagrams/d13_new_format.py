"""D13: the five pieces that teach pparse a new format. See PLAN-diagrams.md.

Example format: a made-up "foo" format whose files start with FOO1 (the same example the
"Writing a Parser" chapter uses). Not a real parser.

Run:  python3 d13_new_format.py [out.svg]
"""

from __future__ import annotations

import sys

from kit import *  # noqa: F401,F403

W, H = 960, 800


def wrap(s: str, n: int):
    words, cur, rows = s.split(), "", []
    for w in words:
        if len(cur) + len(w) + 1 > n and cur:
            rows.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    rows.append(cur)
    return rows


def main(out: str) -> None:
    d = Doc(
        W,
        H,
        "Teaching pparse a new format",
        "A new format needs five pieces. A probe recognises the format when the scanner sniffs a file. A parser "
        "made of small steps turns bytes into nodes. A description registers the parser. An entry in the "
        "registry's list lets pparse find it. A test checks the result. A view is an optional sixth piece. "
        "The example is a made-up format called foo.",
        "d13",
    )
    bg, by, ar, lb, co = (d.layer(n) for n in ("background", "bytes", "arrows", "labels", "callouts"))
    bg.append(rect(0, 0, W, H, "#ffffff", "none", sw=0, ident="page"))
    lb.append(text(W / 2, 44, "Teaching pparse a new format", size=24, weight="700"))
    lb.append(text(W / 2, 70, "Five pieces, each plugged in at one place. The example is a made-up format called foo.", size=16, fill=INK_SOFT))

    # --- where each piece plugs in ---
    ry, rh_ = 104, 46  # registry bar
    fy, fh = 214, 66  # flow row
    cy = fy + fh / 2
    # flow boxes
    fxs = {"file": (40, 150), "sniff": (236, 180), "parse": (462, 180), "tree": (688, 232)}
    by.append(card(*fxs["file"][:1], fy, fxs["file"][1], fh, fill=RAW_FILL, stroke=RAW_STROKE, sw=2.4, rx=10, ident="flow-file"))
    co.append(icon_root(40 + 26, cy))
    lb.append(text(40 + 50, cy - 4, "data.foo", size=16, weight="700", anchor="start"))
    lb.append(text(40 + 50, cy + 18, "begins FOO1", size=14, fill=INK_SOFT, anchor="start"))
    for key, title in (("sniff", "Scanner sniffs"), ("parse", "Parser runs")):
        x, w = fxs[key]
        by.append(card(x, fy + 8, w, fh - 16, fill=MACHINE_FILL, stroke=MACHINE_STROKE, sw=2.2, rx=8, ident=f"flow-{key}"))
        lb.append(text(x + w / 2, cy + 6, title, size=16, weight="700"))
    x, w = fxs["tree"]
    by.append(card(x, fy, w, fh, fill=OK_FILL, stroke=OK_STROKE, sw=2.4, rx=10, ident="flow-tree"))
    co.append(icon_tree(x + 30, cy))
    lb.append(text(x + 58, cy - 4, "Tree of nodes", size=16, weight="700", anchor="start"))
    lb.append(text(x + 58, cy + 18, "the parse result", size=14, fill=INK_SOFT, anchor="start"))
    for a, b in ((190, 236), (416, 462), (642, 688)):
        ar.append(arrow(a + 3, cy, b - 3, cy, stroke=INK, sw=2.6, head="ink"))

    # registry bar above sniff and parse
    rx0, rx1 = 236, 642
    by.append(card(rx0, ry, rx1 - rx0, rh_, fill=MACHINE_FILL, stroke=MACHINE_STROKE, sw=2.4, rx=8, ident="registry"))
    lb.append(text((rx0 + rx1) / 2, ry + 20, "Registry: the approved list of parsers", size=16, weight="700"))
    lb.append(text((rx0 + rx1) / 2, ry + 38, "json, zip, safetensors, ... and foo", size=14, fill=INK_SOFT))
    for x in (236 + 90, 462 + 90):
        ar.append(line(x, ry + rh_ + 2, x, fy + 6, "#9a9a9a", sw=1.8, dash="2 4"))

    # badges at the plug points
    co.append(badge(236 + 16, fy + 8, 1))  # probe at sniff
    co.append(badge(462 + 16, fy + 8, 2))  # parser at parse
    co.append(badge(rx0 + 16, ry + rh_ / 2, 3))  # description at registry
    co.append(badge(rx1 - 16, ry + rh_ / 2, 4))  # list entry at registry
    co.append(badge(688 + fxs["tree"][1] - 16, fy, 5))  # test at tree

    # --- the five cards (+ an optional one) ---
    cwid, cgap = 285, 12.5
    cards = [
        (1, "Probe", "How to recognise the format",
         "Looks at the file's name, its first bytes (the \"magic\") or its structure, and says how sure it is.",
         "probe(sample)", "Plugs in at: the sniff step"),
        (2, "Parser and its steps", "Turns bytes into nodes",
         "Each step reads a little and answers AGAIN (run again), NEXT or ASCEND (this node is done).",
         "FooParsingHeader", "Plugs in at: the parse step"),
        (3, "Description", "A name tag for the parser",
         "Its module name, a label, its probe and how deep to load by default. A register function adds it to a registry.",
         "INFO = ParserInfo(...)", "Plugs in at: the registry"),
        (4, "Entry in the list", "So pparse can find it",
         "Add the module name to the registry's built-in list. Only listed parsers can be run by a scan or named by a saved file.",
         "BUILTIN_PARSER_MODULES", "Plugs in at: the registry"),
        (5, "Test", "So it stays correct",
         "Parse a small generated sample, run the audit (it must find nothing), then save to XML and load it back.",
         "tests/unit/test_foo.py", "Checks: the tree it makes"),
        (0, "A view (optional)", "A convenient way in",
         "Lets people open a file in one call and adds a command such as pparse foo view.",
         "class Foo(View)", "Plugs in at: the command line"),
    ]
    gy = 330
    gh = 234
    for k, (n, head, sub, body, code, where) in enumerate(cards):
        col, row = k % 3, k // 3
        x = 40 + col * (cwid + cgap)
        y = gy + row * (gh + 16)
        opt = n == 0
        by.append(card(x, y, cwid, gh, fill="#ffffff" if not opt else "#fafafa", stroke=INK if not opt else LOST_STROKE, sw=2.2 if not opt else 1.8, rx=12, dash="6 4" if opt else None, ident=f"card-{n or 'view'}"))
        if not opt:
            co.append(badge(x + 26, y + 28, n))
        lb.append(text(x + (50 if not opt else 18), y + 34, head, size=18, weight="700", anchor="start", fill=INK if not opt else INK_SOFT))
        lb.append(text(x + 18, y + 60, sub, size=14, fill=INK_SOFT, anchor="start", italic=True))
        for i, r in enumerate(wrap(body, 36)):
            lb.append(text(x + 18, y + 86 + i * 18, r, size=14, anchor="start"))
        by.append(rect(x + 14, y + gh - 66, cwid - 28, 28, "#f4f4f4", "#d0d0d0", sw=1.2, rx=5))
        lb.append(mono(x + 22, y + gh - 47, code, size=14, fill=INK, anchor="start"))
        lb.append(text(x + 18, y + gh - 14, where, size=14, fill=INK_SOFT, anchor="start"))
    d.h = int(gy + 2 * gh + 16 + 24)
    bg[0] = rect(0, 0, W, d.h, "#ffffff", "none", sw=0, ident="page")
    write(d, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else default_out("13-new-format.svg"))
