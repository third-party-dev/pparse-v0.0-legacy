"""D06: resumable parsing: stop, wait for more, continue. See PLAN-diagrams.md.

Run:  python3 d06_resumable.py [out.svg]
"""

from __future__ import annotations

import sys

from kit import *  # noqa: F401,F403

W, H = 960, 700
X0, X1 = 40.0, 920.0


def fx(f):
    return X0 + f * (X1 - X0)


def main(out: str) -> None:
    d = Doc(
        W,
        H,
        "Resumable parsing: not enough data yet is not a failure",
        "A parser step that needs more bytes than are available raises 'not yet' before consuming anything. "
        "Everything parsed so far is kept and the position does not move. When more data arrives the same step "
        "runs again from the same spot. A step can also answer keep going, step finished, node complete, or "
        "not mine.",
        "d06",
    )
    bg, by, ar, lb, co = (d.layer(n) for n in ("background", "bytes", "arrows", "labels", "callouts"))
    bg.append(rect(0, 0, W, H, "#ffffff", "none", sw=0, ident="page"))
    lb.append(text(W / 2, 44, "Stop, wait, continue", size=24, weight="700"))
    lb.append(text(W / 2, 70, "When the data runs out mid-step, pparse puts the work down exactly where it was.", size=16, fill=INK_SOFT))

    # --- 1. data ends mid-step
    lb.append(text(40, 112, "1. The data ends in the middle of a step", size=19, weight="700", anchor="start"))
    sy = 126
    strip_row(
        by, lb, X0, X1, sy, 46,
        [
            (0.0, 0.10, "ok", ["header"]),
            (0.10, 0.34, "ok", ["entry 1"]),
            (0.34, 0.58, "ok", ["entry 2"]),
            (0.58, 0.62, "part", []),
            (0.62, 1.0, "lost", ["the rest has not arrived"]),
        ],
        "rowA",
    )
    pinx = fx(0.58)
    ar.append(arrow(pinx, 214, pinx, sy + 46 + 3, stroke=INK, sw=2.6, head="ink"))
    lb.append(text(pinx + 12, 196, "the position stays here", size=14, weight="700", anchor="start"))
    co.append(card(40, 214, 580, 84, fill="#fff8dc", stroke=WINDOW_STROKE, sw=2, rx=10))
    co.append(text(56, 240, "The step reading entry 3's header needs 40 bytes.", size=16, weight="700", anchor="start"))
    co.append(text(56, 262, "Only 12 are here, so it says “not yet” before taking anything.", size=14, anchor="start"))
    co.append(text(56, 282, "Nothing was consumed, so the position has not moved.", size=14, anchor="start"))
    co.append(card(640, 214, 280, 84, fill=OK_FILL, stroke=OK_STROKE, sw=2, rx=10))
    co.append(icon_check(664, 240, 11))
    co.append(text(684, 246, "Everything so far is kept", size=16, weight="700", anchor="start"))
    co.append(text(660, 270, "header, entry 1 and entry 2 are", size=14, anchor="start"))
    co.append(text(660, 288, "finished results you can use.", size=14, anchor="start"))

    # --- transition
    ar.append(arrow(60, 314, 60, 366, stroke=INK, sw=3, head="ink"))
    lb.append(text(80, 338, "More data arrives", size=16, weight="700", anchor="start"))
    lb.append(text(80, 358, "(a download finishes, a decompressor produces more…)", size=14, fill=INK_SOFT, anchor="start"))

    # --- 2. same step, same spot
    lb.append(text(40, 396, "2. The same step runs again, from the same spot", size=19, weight="700", anchor="start"))
    sy2 = 410
    strip_row(
        by, lb, X0, X1, sy2, 46,
        [
            (0.0, 0.10, "ok", ["header"]),
            (0.10, 0.34, "ok", ["entry 1"]),
            (0.34, 0.58, "ok", ["entry 2"]),
            (0.58, 0.80, "ok", ["entry 3"]),
            (0.80, 1.0, "lost", ["parsing carries on"]),
        ],
        "rowB",
    )
    co.append(icon_check(56, 486, 11))
    co.append(text(76, 492, "This time 40 bytes are there, so the step succeeds and parsing carries on.", size=16, weight="700", anchor="start"))

    # --- how a step answers
    co.append(line(40, 516, W - 40, 516, "#dcdcdc", sw=1.5))
    co.append(text(40, 546, "How a step can answer", size=19, weight="700", anchor="start"))
    cards = [
        ("Keep going", "AGAIN", ["Run a step again,", "usually the next one."], MACHINE_FILL, MACHINE_STROKE),
        ("Step finished", "NEXT", ["Drop this step and", "run the one under it."], MACHINE_FILL, MACHINE_STROKE),
        ("Node complete", "ASCEND", ["Everything this node", "needs has been read."], MACHINE_FILL, MACHINE_STROKE),
        ("Not yet", "EndOfData", ["Not enough data", "right now. Nothing", "consumed. Try again."], "#fff8dc", WINDOW_STROKE),
        ("Not mine", "UnsupportedFormat", ["These bytes do not", "fit this format."], "#fbe3e0", CUT),
    ]
    cw, gap = 170.0, 7.5
    for i, (head, code, rows, fill, stroke) in enumerate(cards):
        x = 40 + i * (cw + gap)
        star = head == "Not yet"
        co.append(card(x, 562, cw, 108, fill=fill, stroke=stroke, sw=3.2 if star else 1.8, rx=10))
        co.append(text(x + 12, 586, head, size=16, weight="700", anchor="start"))
        co.append(mono(x + 12, 604, code, size=14, anchor="start"))
        co.extend(lines(x + 12, 626, rows, size=14, anchor="start", lead=17))

    write(d, out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else default_out("06-resumable.svg"))
