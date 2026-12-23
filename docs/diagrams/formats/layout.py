"""Draw a format's file layout from a short description.

Each ``fmt_<format>.py`` script next to this file (the prefix keeps names such as json or xml from hiding Python modules) describes one format with ``Layout``:

    d = Layout("gguf", "GGUF model file (.gguf)", "One file: a header, a table of metadata, a table of tensors, then the weights.",
               facts=["Starts with the 4 bytes GGUF", "Little-endian"])
    f = d.file("model.gguf", [P(2, "magic", "GGUF"), P(3, "header", "header", "version, counts"), ...])
    d.zoom(f, 1, "Inside the header", [P(1, "header", "version"), ...], ruler=["4", "8", "16", "24"])
    d.link(f, 3, f, 5, "offset")
    d.save()

``P(width, kind, label, sub)`` is one region: ``width`` is a relative width (the drawing is not to scale), ``kind``
is a role from ``kit.LAYOUT_STYLE`` (magic, header, index, meta, data, compressed, code, nested, pad, opaque, more).
Regions too narrow for their words get a numbered disc and a line in the key under the picture.

Run a script with ``python3 fmt_<format>.py`` (not ``-I``: the kit is found through this file's path).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "diagrams"))

from kit import (  # noqa: E402
    INK,
    INK_SOFT,
    LAYOUT_STYLE,
    LINK_FILL,
    LINK_STROKE,
    DERIVED_STROKE,
    Doc,
    badge,
    icon_envelope,
    icon_gear,
    icon_root,
    line,
    mono,
    path,
    poly,
    rect,
    text,
    write,
)

W, X0, X1 = 960, 40, 920
MIN_PIECE = 34


def tw(s: str, size: float, bold: bool = False) -> float:
    """Rough rendered width of ``s`` (Inter / DejaVu Sans)."""
    return len(s) * size * (0.57 if bold else 0.53)


def wrap(s: str, size: float, width: float, bold: bool = False) -> List[str]:
    out, cur = [], ""
    for word in s.split():
        trial = f"{cur} {word}".strip()
        if cur and tw(trial, size, bold) > width:
            out.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        out.append(cur)
    return out or [""]


@dataclass
class P:
    """One region of a strip."""

    w: float
    kind: str
    label: str
    sub: Optional[str] = None


@dataclass
class Strip:
    kind: str  # "file" or "zoom"
    heading: str
    pieces: List[P]
    ruler: Optional[Sequence[Optional[str]]] = None
    parent: Optional[Tuple[int, int]] = None  # (strip index, piece index) for zooms
    note: Optional[str] = None
    xs: List[float] = field(default_factory=list)
    y: float = 0.0
    h: float = 56.0


class Layout:
    def __init__(self, ident: str, title: str, subtitle: str, facts: Sequence[str] = (), closing: Optional[str] = None):
        self.ident, self.title, self.subtitle = ident, title, subtitle
        self.facts = list(facts)
        self.closing_text = closing
        self.strips: List[Strip] = []
        self.links: List[Tuple[int, int, int, int, str]] = []

    # ---- description -------------------------------------------------------------------------------------

    def file(self, name: str, pieces: Sequence[P], ruler=None, note: Optional[str] = None) -> int:
        self.strips.append(Strip("file", name, list(pieces), ruler, note=note))
        return len(self.strips) - 1

    def zoom(self, parent: int, piece: int, heading: str, pieces: Sequence[P], ruler=None) -> int:
        if not 0 <= piece < len(self.strips[parent].pieces):
            raise IndexError(f"{self.ident}: zoom into piece {piece} of strip {parent}")
        self.strips.append(Strip("zoom", heading, list(pieces), ruler, parent=(parent, piece), h=48.0))
        return len(self.strips) - 1

    def link(self, a: int, i: int, b: int, j: int, label: str = "") -> None:
        if not (a == b or b == a + 1):
            raise ValueError(f"{self.ident}: links join regions of one strip or of the next strip")
        self.links.append((a, i, b, j, label))

    def closing(self, s: str) -> None:
        self.closing_text = s

    # ---- drawing -----------------------------------------------------------------------------------------

    @staticmethod
    def _xs(pieces: Sequence[P]) -> List[float]:
        total = X1 - X0
        weights = [max(p.w, 0.01) for p in pieces]
        fixed = [False] * len(pieces)
        for _ in range(len(pieces)):
            free = sum(w for w, f in zip(weights, fixed) if not f)
            room = total - MIN_PIECE * sum(fixed)
            widths = [MIN_PIECE if f else w / free * room for w, f in zip(weights, fixed)]
            small = [k for k, wd in enumerate(widths) if wd < MIN_PIECE and not fixed[k]]
            if not small:
                break
            for k in small:
                fixed[k] = True
        xs = [X0]
        for wd in widths:
            xs.append(xs[-1] + wd)
        return xs

    def save(self, out: Optional[str] = None) -> str:
        out = out or str(Path(sys.argv[0]).resolve().with_name(f"{self.ident}.svg"))
        svg = self.render()
        write(svg, out)
        return out

    def render(self) -> Doc:
        bg, by, ar, lb, co = [], [], [], [], []
        key: List[Tuple[int, str, Optional[str]]] = []
        kinds: List[str] = []

        y = 44.0
        lb.append(text(X0, y, self.title, size=24, weight="bold", anchor="start"))
        y += 28
        for row in wrap(self.subtitle, 16, X1 - X0):
            lb.append(text(X0, y, row, size=16, fill=INK_SOFT, anchor="start"))
            y += 21
        # facts: small chips
        if self.facts:
            y += 4
            x = X0
            for fact in self.facts:
                cw = len(fact) * 14 * 0.58 + 24
                if x + cw > X1:
                    x, y = X0, y + 36
                bg.append(rect(x, y, cw, 28, "#f4f6f8", "#c9ced6", sw=1.2, rx=14))
                lb.append(text(x + cw / 2, y + 19, fact, size=14, fill=INK))
                x += cw + 10
            y += 28
        y += 18

        letters = iter("ABCDEFGHIJKLMNOP")
        above_links = {a for a, _, b, _, _ in self.links if a == b}
        cross_from = {a for a, _, b, _, _ in self.links if b == a + 1}
        for n, s in enumerate(self.strips):
            s.xs = self._xs(s.pieces)
            adjacent = s.kind == "zoom" and s.parent[0] == n - 1
            if s.kind == "file":
                y += 6
                lb.append(icon_root(X0 + 8, y + 2))
                lb.append(rect(X0 + 22, y - 12, tw(s.heading, 16, True) + 12, 22, "#ffffff", "none", sw=0, rx=4))
                lb.append(text(X0 + 26, y + 6, s.heading, size=16, weight="bold", anchor="start"))
                note = s.note or ("not to scale" if n == 0 else None)
                if note:
                    lb.append(text(X0 + 40 + tw(s.heading, 16, True), y + 6, f"({note})", size=14, fill=INK_SOFT, anchor="start", italic=True))
                y += 18
            elif adjacent:
                p = self.strips[s.parent[0]]
                i = s.parent[1]
                top = p.y + p.h
                y += 62
                bg.append(poly([(p.xs[i], top), (p.xs[i + 1], top), (X1, y - 4), (X0, y - 4)], LINK_FILL, LINK_STROKE, sw=1.5))
                hw = tw(s.heading, 16, True) + 20
                lb.append(rect(W / 2 - hw / 2, y - 30, hw, 24, "#ffffff", LINK_STROKE, sw=1, rx=12))
                lb.append(text(W / 2, y - 13, s.heading, size=16, weight="bold"))
            else:
                p = self.strips[s.parent[0]]
                i = s.parent[1]
                letter = next(letters)
                co.append(badge(p.xs[i + 1] - 14, p.y, letter, r=12, fill=INK_SOFT))
                y += 22
                co.append(badge(X0 + 12, y - 6, letter, r=12, fill=INK_SOFT))
                lb.append(text(X0 + 32, y, s.heading, size=16, weight="bold", anchor="start"))
                y += 14
            if n in above_links:
                y += 46 + 12 * max(0, max(sum(1 for a2, i2, b2, _, _ in self.links if a2 == b2 == n and i2 == i0) for i0 in range(len(s.pieces))) - 1)
            s.y = y
            self._strip(s, n, by, lb, co, key, kinds)
            y += s.h
            if s.ruler:
                self._ruler(s, lb)
                y += 30
            y += 52 if n in cross_from else 18

        # links
        used: Dict[Tuple[int, int], int] = {}
        for a, i, b, j, label in self.links:
            sa, sb = self.strips[a], self.strips[b]
            nth = used.get((a, i), 0)
            used[(a, i)] = nth + 1
            top_lift = 14 * nth
            xa = (sa.xs[i] + sa.xs[i + 1]) / 2
            xb = (sb.xs[j] + sb.xs[j + 1]) / 2
            if a == b:  # leave from the right part of a region, arrive at the left part: arcs never share a point
                xa += (min(10, (sa.xs[i + 1] - sa.xs[i]) / 4) + 12 * nth) * (1 if xb > xa else -1)
                xb -= min(10, (sb.xs[j + 1] - sb.xs[j]) / 4) * (1 if xb > xa else -1)
            if a == b:
                top = sa.y - 40 - top_lift
                ar.append(path(f"M{xa:.1f},{sa.y - 2:.1f} C{xa:.1f},{top:.1f} {xb:.1f},{top:.1f} {xb:.1f},{sa.y - 4:.1f}", head="soft"))
                lx, ly = (xa + xb) / 2, sa.y - 31 - top_lift * 0.75
            else:
                y0 = sa.y + sa.h + (30 if sa.ruler else 0)
                y1 = sb.y - 4
                mid = (y0 + y1) / 2
                ar.append(path(f"M{xa:.1f},{sa.y + sa.h + 2:.1f} C{xa:.1f},{mid:.1f} {xb:.1f},{mid:.1f} {xb:.1f},{y1:.1f}", head="soft"))
                lx, ly = (xa + xb) / 2, mid
            if label:
                lw = tw(label, 14) + 12
                co.append(rect(lx - lw / 2, ly - 13, lw, 19, "#ffffff", "none", sw=0, rx=4))
                co.append(text(lx, ly + 1, label, size=14, fill=INK_SOFT, italic=True))

        # key to numbered regions
        if key:
            y += 6
            lb.append(text(X0, y + 8, "Key to the numbered regions", size=16, weight="bold", anchor="start"))
            y += 22
            cols = 2 if len(key) > 3 else 1
            colw = (X1 - X0) / cols
            rows = (len(key) + cols - 1) // cols
            col_y = [y] * cols
            for k, (num, label, sub) in enumerate(key):
                c = k // rows
                cx = X0 + c * colw
                yy = col_y[c]
                co.append(badge(cx + 12, yy + 10, num, r=12))
                body = label + (f": {sub}" if sub else "")
                rows_txt = wrap(body, 15, colw - 44)
                for r_, t in enumerate(rows_txt):
                    lb.append(text(cx + 32, yy + 16 + r_ * 19, t, size=15, anchor="start"))
                col_y[c] = yy + 8 + 19 * len(rows_txt) + 8
            y = max(col_y) + 6

        # legend
        y += 8
        x = X0
        lb.append(text(X0, y + 14, "Colors", size=14, weight="bold", fill=INK_SOFT, anchor="start"))
        x += 58
        for kind in kinds:
            fill, stroke, dash, name = LAYOUT_STYLE[kind]
            iw = 30 + 8 + len(name) * 14 * 0.58 + 20
            if x + iw > X1:
                x, y = X0 + 58, y + 30
            by.append(rect(x, y, 30, 20, fill, stroke, sw=1.8, dash=dash))
            if kind == "compressed":
                by.append(icon_gear(x + 15, y + 10, r=4.5))
            if kind == "nested":
                by.append(icon_envelope(x + 15, y + 10, w=18, h=12))
            lb.append(text(x + 38, y + 15, name, size=14, fill=INK, anchor="start"))
            x += iw
        y += 34

        if self.closing_text:
            y += 6
            for row in wrap(self.closing_text, 16, X1 - X0):
                lb.append(text(X0, y + 12, row, size=16, fill=INK_SOFT, anchor="start", italic=True))
                y += 21
        height = int(y + 24)

        top = [p.label for p in self.strips[0].pieces if p.kind != "more"]
        desc = f"{self.title}. {self.subtitle} From start to end: {', '.join(top)}."
        doc = Doc(W, height, f"{self.title}: file layout", desc, f"layout-{self.ident}")
        bgl = doc.layer("background")
        bgl.append(rect(0, 0, W, height, "#ffffff", "none", sw=0))
        bgl.extend(bg)
        doc.layer("bytes").extend(by)
        doc.layer("arrows").extend(ar)
        doc.layer("labels").extend(lb)
        doc.layer("callouts").extend(co)
        return doc

    def _strip(self, s: Strip, n: int, by, lb, co, key, kinds) -> None:
        for i, p in enumerate(s.pieces):
            if p.kind not in LAYOUT_STYLE:
                raise KeyError(f"{self.ident}: unknown kind {p.kind!r}")
            if p.kind not in kinds:
                kinds.append(p.kind)
            fill, stroke, dash, _ = LAYOUT_STYLE[p.kind]
            xa, xb = s.xs[i], s.xs[i + 1]
            wd = xb - xa
            by.append(rect(xa, s.y, wd, s.h, fill, stroke, sw=2, dash=dash, ident=f"s{n}-p{i}-{p.kind}"))
            icon_room = 0
            if p.kind == "compressed" and wd >= 70:
                by.append(icon_gear(xa + 14, s.y + 14, r=5, color=DERIVED_STROKE))
                icon_room = 22
            if p.kind == "nested" and wd >= 70:
                by.append(icon_envelope(xa + 18, s.y + 14, w=20, h=13))
                icon_room = 26
            cx, cy = (xa + xb) / 2 + icon_room / 2, s.y + s.h / 2
            avail = wd - 12 - icon_room
            label = p.label
            italic = p.kind == "more"
            fits1 = tw(label, 16, True) <= avail
            fits2 = p.sub is None or tw(p.sub, 14) <= avail
            backing = p.kind in ("opaque", "index")
            if fits1 and fits2:
                rows = [(label, 16, "600")] + ([(p.sub, 14, "normal")] if p.sub else [])
                if backing:
                    bw = max(tw(r[0], r[1], r[2] == "600") for r in rows) + 12
                    bh = 20 * len(rows) + 4
                    lb.append(rect(cx - bw / 2, cy - bh / 2, bw, bh, "#ffffff", "none", sw=0, rx=5))
                if len(rows) == 1:
                    lb.append(text(cx, cy + 5.5, label, size=16, weight="600", italic=italic))
                else:
                    lb.append(text(cx, cy - 3, label, size=16, weight="600", italic=italic))
                    lb.append(text(cx, cy + 15, p.sub, size=14, fill=INK_SOFT))
            elif fits1 and p.sub:
                # the name fits, its note does not: the note goes to the key
                if backing:
                    bw = tw(label, 16, True) + 12
                    lb.append(rect(cx - bw / 2, cy - 14, bw, 24, "#ffffff", "none", sw=0, rx=5))
                lb.append(text(cx, cy + 3, label, size=16, weight="600", italic=italic))
                num = self._key_number(key, label, p.sub)
                co.append(badge(xb - 13, s.y + s.h - 1, num, r=10))
            elif tw(label, 14) <= avail and p.kind != "more":
                if backing:
                    bw = tw(label, 14) + 10
                    lb.append(rect(cx - bw / 2, cy - 12, bw, 20, "#ffffff", "none", sw=0, rx=5))
                lb.append(text(cx, cy + (3 if p.sub else 5), label, size=14, fill=INK, italic=italic))
                if p.sub:
                    num = self._key_number(key, label, p.sub)
                    co.append(badge(xb - 13, s.y + s.h - 1, num, r=10))
            elif p.kind != "more" and " " in label and s.h >= 44 and all(tw(r, 14) <= avail for r in wrap(label, 14, avail)) and len(wrap(label, 14, avail)) == 2:
                # two short lines at 14 px; a note goes to the key
                rows = wrap(label, 14, avail)
                if backing:
                    bw = max(tw(r, 14) for r in rows) + 10
                    lb.append(rect(cx - bw / 2, cy - 19, bw, 36, "#ffffff", "none", sw=0, rx=5))
                lb.append(text(cx, cy - 3, rows[0], size=14, fill=INK, italic=italic))
                lb.append(text(cx, cy + 14, rows[1], size=14, fill=INK, italic=italic))
                if p.sub:
                    num = self._key_number(key, label, p.sub)
                    co.append(badge(xb - 13, s.y + s.h - 1, num, r=10))
            elif p.kind == "more" and wd >= 30:
                lb.append(text(cx, cy + 5.5, "…", size=18, weight="bold", fill=INK_SOFT))
                if label not in ("…", "..."):
                    num = self._key_number(key, label, p.sub)
                    co.append(badge(cx, s.y + s.h - 2, num, r=11))
            else:
                num = self._key_number(key, label, p.sub)
                co.append(badge(cx - icon_room / 2 if wd < 60 else cx, cy, num, r=12))

    @staticmethod
    def _key_number(key, label, sub) -> int:
        for num, l2, s2 in key:
            if (l2, s2) == (label, sub):
                return num
        key.append((len(key) + 1, label, sub))
        return len(key)

    def _ruler(self, s: Strip, lb) -> None:
        last = -1e9
        base = s.y + s.h
        for k, label in enumerate(s.ruler):
            if label is None or k >= len(s.xs):
                continue
            x = s.xs[k]
            lb.append(line(x, base, x, base + 6, INK_SOFT, sw=1.5))
            w = tw(label, 14) * 1.05
            anchor = "start" if k == 0 else ("end" if k == len(s.xs) - 1 else "middle")
            left = x if anchor == "start" else (x - w if anchor == "end" else x - w / 2)
            if left < last + 6:
                continue
            lb.append(mono(x, base + 25, label, size=14, anchor=anchor))
            last = left + w
