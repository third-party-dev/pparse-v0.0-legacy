"""The difference between a candidate table and the nearest version the index knows, for review before update.py.

    python3 compare.py CANDIDATE.json [--index INDEX]

Nearest: the same producer, else the same major.minor and revision, else the same revision. Printed per tag: same, renumbered (the layer
type is known under another tag), new, changed (a tag whose layer type is not the same: never accepted without a look), and the tags of the
nearest version not seen in the candidate."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def nearest(index, producer, revision):
    def mm(p):
        return ".".join(p.split(".")[:2]) if p else None

    versions = index["versions"]
    for test in (lambda v: v["producer"] == producer and v["revision"] == revision,
                 lambda v: producer and mm(v["producer"]) == mm(producer) and v["revision"] == revision,
                 lambda v: v["revision"] == revision):
        found = [v for v in versions if test(v)]
        if found:
            return sorted(found, key=lambda v: str(v["producer"]))[-1]
    return None


def tags_of(index, v):
    if v and v.get("shares"):
        v = next(x for x in index["versions"] if [x["producer"], x["revision"]] == list(v["shares"]))
    return v["tags"] if v else {}


def compare(index, c):
    near = nearest(index, c["producer"], c["revision"])
    known = tags_of(index, near)
    by_type = {}
    for t, e in known.items():
        by_type.setdefault(e["layer"], []).append(t)
    lines = []
    for t, e in sorted(c["tags"].items()):
        old = known.get(t)
        if old and old["layer"] == e["layer"]:
            lines.append(("same", t, e["layer"], ""))
        elif old:
            lines.append(("changed", t, e["layer"], "was %s" % old["layer"]))
        elif e["layer"] in by_type:
            lines.append(("renumbered", t, e["layer"], "was %s" % ", ".join(by_type[e["layer"]])))
        else:
            lines.append(("new", t, e["layer"], ""))
    for t in sorted(set(known) - set(c["tags"]) - set(c.get("unsettled", {}))):
        lines.append(("not seen", t, known[t]["layer"], ""))
    for t, u in sorted(c.get("unsettled", {}).items()):
        lines.append(("unsettled", t, "/".join(u["seen"]) or "-", "%d observations" % u["observations"]))
    return near, lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("candidate")
    p.add_argument("--index", default=common.INDEX)
    o = p.parse_args(argv)
    index, cand = common.load(o.index), common.load(o.candidate)
    changed = False
    for c in cand["candidates"]:
        near, lines = compare(index, c)
        where = "%s rev %s" % (near["producer"], near["revision"]) if near else "nothing"
        print("%s rev %s (%s), nearest: %s" % (c["producer"], c["revision"], cand["method"], where))
        for what, t, layer, note in lines:
            print("  %-10s %s %-16s %s" % (what, t, layer, note))
            changed |= what == "changed"
    return 2 if changed else 0


if __name__ == "__main__":
    raise SystemExit(main())
