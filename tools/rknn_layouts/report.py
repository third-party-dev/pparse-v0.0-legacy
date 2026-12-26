"""Compare solved layouts with the index of yanntnxt (yannt-jtxy): ``python3 report.py SOLVED.json... [--index INDEX] [--write]``.

For each (platform, dtype, operator): same (the index has this rule for the toolkit version), widen (the rule of the nearest earlier version is
the same: its range is made wider), changed (another rule than that of the nearest earlier version), new, few (solved from less than
MIN_SHAPES shapes: too little to go by), and unsolved (with the reason). ``--write`` puts what is new, changed or wider into the index."""

import argparse
import json
import os
import re

INDEX = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "yanntnxt", "python", "thirdparty", "yanntnxt", "data", "rknn-layouts.json"))
MIN_SHAPES = 10


def version(text):
    m = re.match(r"\s*v?(\d+(?:\.\d+)*)", text or "")
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("solved", nargs="+")
    p.add_argument("--index", default=INDEX)
    p.add_argument("--write", action="store_true")
    o = p.parse_args(argv)
    solved = []
    for path in o.solved:
        with open(path) as f:
            solved += json.load(f)["solved"]
    with open(o.index) as f:
        index = json.load(f)
    rules, lines = index["rules"], []
    for e in sorted(solved, key=lambda e: (e["platform"], e["dtype"], e["operator"], version(e["toolkit"]))):
        toolkit, rule, shapes, now = e["toolkit"], e["rule"], e["read"], version(e["toolkit"])
        new = {"platform": e["platform"], "dtype": e["dtype"], "operator": e["operator"], "toolkit": {"from": toolkit, "to": toolkit}, "rule": rule, "shapes": shapes}
        same_key = [r for r in rules if all(r[k] == new[k] for k in ("platform", "dtype", "operator"))]
        covers = [r for r in same_key if version(r["toolkit"]["from"]) <= now <= version(r["toolkit"]["to"])]
        earlier = sorted((r for r in same_key if version(r["toolkit"]["to"]) < now), key=lambda r: version(r["toolkit"]["to"]))
        if rule is None:
            what, note = "unsolved", e.get("error") or "%d shapes, none read: %s" % (len(e["shapes"]), e["shapes"][0].get("error"))
        elif shapes < MIN_SHAPES:
            what, note = "few", "%d shapes: %s" % (shapes, rule)
        elif covers:
            what = "same" if covers[0]["rule"] == rule else "changed"
            note = "already in the index" if what == "same" else "the index has %s for this version, now %s: look at the probes" % (covers[0]["rule"], rule)
        elif earlier and earlier[-1]["rule"] == rule:
            what, note = "widen", "%s..%s to %s" % (earlier[-1]["toolkit"]["from"], earlier[-1]["toolkit"]["to"], toolkit)
            earlier[-1]["toolkit"]["to"] = toolkit
            earlier[-1]["shapes"] = min(shapes, earlier[-1]["shapes"])
        else:
            what, note = ("changed", "was %s, now %s" % (earlier[-1]["rule"], rule)) if earlier else ("new", str(rule))
            rules.append(new)
        lines.append((what, toolkit, e["platform"], e["dtype"], e["operator"], note))
    for what, toolkit, platform, dtype, operator, note in lines:
        print("%-9s %-7s %-8s %-4s %-28s %s" % (what, toolkit, platform, dtype, operator, note))
    if o.write:
        rules.sort(key=lambda r: (r["platform"], r["dtype"], r["operator"], version(r["toolkit"]["from"])))
        head = json.dumps({k: v for k, v in index.items() if k != "rules"}, indent=1, ensure_ascii=False)
        with open(o.index, "w") as f:
            f.write(head[:-2] + ',\n "rules": [' + ",".join("\n  " + json.dumps(r) for r in rules) + "\n ]\n}\n")
    return 2 if any(x[0] in ("changed", "unsolved") for x in lines) else 0


if __name__ == "__main__":
    raise SystemExit(main())
