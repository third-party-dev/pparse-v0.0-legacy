"""D12: the scanner turns a folder into a report, watched by a memory foreman. See PLAN-diagrams.md.

Run:  python3 d12_scanner.py [out.svg]
"""

from __future__ import annotations

import sys

from kit import *  # noqa: F401,F403

W, H = 960, 760


def main(out: str) -> None:
    d = Doc(
        W,
        H,
        "Pointing pparse at a folder",
        "The scanner walks a folder, sniffs each file to see what it is, groups companion files, parses each match "
        "as far as the settings allow, and writes one report line per file. Archives such as zip files send their "
        "members back through the same steps. A memory foreman watches the parse step and unloads old results when "
        "memory gets tight.",
        "d12",
    )
    bg, by, ar, lb, co = (d.layer(n) for n in ("background", "bytes", "arrows", "labels", "callouts"))
    bg.append(rect(0, 0, W, H, "#ffffff", "none", sw=0, ident="page"))
    lb.append(text(W / 2, 44, "Pointing pparse at a folder", size=24, weight="700"))
    lb.append(text(W / 2, 70, "Five steps for every file, one report line each, and a foreman who watches the memory.", size=16, fill=INK_SOFT))

    # --- the five steps ---
    bw, gapx, top, bh = 150, 32.5, 150, 54
    steps = [
        ("Walk", ["list the folder's", "files, skipping the", "ones you excluded"]),
        ("Sniff", ["peek at the start", "and end of each", "file and ask which", "parser fits best"]),
        ("Group", ["pair up companion", "files, such as", "model.xml and", "model.bin"]),
        ("Parse", ["open each match and", "load it as far as", "the settings allow"]),
        ("Report", ["write one line", "per file, however", "it went"]),
    ]
    xs = [40 + k * (bw + gapx) for k in range(5)]
    for k, (title, desc) in enumerate(steps):
        x = xs[k]
        by.append(card(x, top, bw, bh, fill=MACHINE_FILL, stroke=MACHINE_STROKE, sw=2.2, rx=8, ident=f"step-{title.lower()}"))
        co.append(badge(x + 22, top + bh / 2, k + 1, r=13))
        lb.append(text(x + 46, top + bh / 2 + 6, title, size=18, weight="700", anchor="start"))
        for i, r in enumerate(desc):
            lb.append(text(x + bw / 2, top + bh + 24 + i * 18, r, size=14, fill=INK_SOFT))
        if k:
            ar.append(arrow(xs[k - 1] + bw + 3, top + bh / 2, x - 3, top + bh / 2, stroke=INK, sw=2.6, head="ink"))

    # --- loop for archives: leaves the top of the Parse step, re-enters the top of Walk ---
    ly = top - 30
    px = xs[3] + bw / 2
    wx_ = xs[0] + bw / 2
    ar.append(path(f"M{px},{top - 2} V{ly} H{wx_} V{top - 4}", stroke=INK_SOFT, sw=2.2, dash="7 5", head="soft"))
    lb.append(text(40, ly - 10, "Archives (a zip, say): each member goes back to step 1, up to 8 levels deep by default.", size=14, fill=INK, anchor="start", weight="600"))

    # --- bottom left: the report ---
    by0 = top + bh + 78 + 56
    co.append(line(40, by0 - 20, W - 40, by0 - 20, "#dcdcdc", sw=1.5))
    co.append(text(40, by0 + 8, "The report: one line per file", size=20, weight="700", anchor="start"))
    co.append(text(40, by0 + 30, "Example lines. The real report is one JSON line per file.", size=14, fill=INK_SOFT, anchor="start"))
    rows = [
        ("weights.safetensors", "matched", "ok", "recognised and parsed"),
        ("model.xml + model.bin", "group", "ok", "two files treated as one"),
        ("huge.pt", "deferred", "lost", "not enough memory"),
        ("notes.txt", "unmatched", "lost", "no parser recognised it"),
    ]
    rh = 44
    ry0 = by0 + 48
    for n, (fname, status, kind, meaning) in enumerate(rows):
        y = ry0 + n * rh
        by.append(rect(40, y, 500, rh - 6, "#ffffff", "#c8c8c8", sw=1.4, rx=6))
        lb.append(mono(54, y + 24, fname, size=14, fill=INK, anchor="start"))
        fill, stroke, dash = (OK_FILL, OK_STROKE, None) if kind == "ok" else (LOST_FILL, LOST_STROKE, "5 3")
        by.append(rect(244, y + 6, 104, 26, fill, stroke, sw=1.8, rx=13, dash=dash))
        lb.append(text(296, y + 24, status, size=14, weight="700" if kind == "ok" else "normal", fill=INK, italic=(kind != "ok")))
        lb.append(text(360, y + 24, meaning, size=14, fill=INK_SOFT, anchor="start"))
    # --- bottom right: the foreman ---
    fx, fw = 572, 348
    fy = by0 + 4
    fh = 4 * rh + 46
    by.append(card(fx, fy, fw, fh, fill="#ffffff", stroke=MACHINE_STROKE, sw=2.2, rx=10, ident="foreman"))
    lb.append(text(fx + 16, fy + 28, "The memory foreman", size=18, weight="700", anchor="start"))
    co.append(badge(fx + fw - 28, fy + 23, 4, r=13))
    lb.append(text(fx + fw - 48, fy + 28, "watches step", size=14, fill=INK_SOFT, anchor="end"))
    # gauge: example limit 8 GB; tidy-up line at 80 percent
    gx, gy, gw, gh = fx + 16, fy + 66, fw - 32, 26
    soft = gw * 0.8
    by.append(rect(gx, gy, soft, gh, OK_FILL, OK_STROKE, sw=2))
    by.append(rect(gx + soft, gy, gw - soft, gh, DERIVED_FILL, DERIVED_STROKE, sw=2))
    lb.append(text(gx, gy - 8, "0", size=14, fill=INK_SOFT, anchor="start"))
    lb.append(text(gx + soft, gy - 8, "6.4 GB: start tidying", size=14, fill=INK, anchor="middle"))
    lb.append(text(gx + gw, gy + gh + 18, "8 GB limit", size=14, fill=INK_SOFT, anchor="end"))
    ar.append(line(gx + soft, gy - 4, gx + soft, gy + gh + 4, INK, sw=2))
    for i, r in enumerate([
        "Asks before every big read: is there room?",
        "Above 80%: unloads old results (they load",
        "again when asked) before reading more.",
        "No room even then: the file is reported",
        "as deferred and the scan moves on.",
    ]):
        lb.append(text(fx + 16, gy + gh + 44 + i * 18, r, size=14, anchor="start", fill=INK if i in (0,) else INK_SOFT))
    lb.append(text(W / 2, fy + fh + 30, "Files nothing recognised are listed in the report, but are never opened as results.", size=14, italic=True))
    d.h = int(fy + fh + 50)
    bg[0] = rect(0, 0, W, d.h, "#ffffff", "none", sw=0, ident="page")
    write(d, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else default_out("12-scanner.svg"))
