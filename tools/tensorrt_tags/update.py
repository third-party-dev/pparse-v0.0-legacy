"""Add a reviewed candidate table to the index of yanntnxt.

    python3 update.py CANDIDATE.json --source TEXT [--gpu NAME] [--probe-set VERSION] [--date YYYY-MM-DD] [--index INDEX]

A version that is not in the index is added with its provenance; if its table (from the inspector) equals one that is, it is recorded as sharing it. For a version
that is: an inspector entry replaces an inferred one, an inferred entry never replaces an inspector one, and a tag whose layer type would
change is refused (fix the candidate or the index by hand after a look). Unsettled tags are not added."""

import argparse
import datetime
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def update(index, cand, provenance):
    report = []
    for c in cand["candidates"]:
        key = [c["producer"], c["revision"]]
        v = next((x for x in index["versions"] if [x["producer"], x["revision"]] == key), None)
        if v is None:
            # Only a table from the inspector is whole enough to be the same as another: an inferred one names what it saw.
            same = cand["method"] == "inspector" and next((x for x in index["versions"] if not x.get("shares") and x["tags"] and {t: e["layer"] for t, e in x["tags"].items()} == {t: e["layer"] for t, e in c["tags"].items()}), None)
            v = {"producer": c["producer"], "revision": c["revision"], "arch": c.get("arch"), "shares": [same["producer"], same["revision"]] if same else None,
                 "provenance": provenance, "tags": {} if same else dict(sorted(c["tags"].items()))}
            index["versions"].append(v)
            report.append("%s rev %s: added%s" % (c["producer"], c["revision"], ", sharing %s rev %s" % tuple(v["shares"]) if same else " with %d tags" % len(c["tags"])))
            continue
        if v.get("shares"):
            common.fail("%s rev %s shares a table: give it its own by hand before updating it" % tuple(key))
        added = 0
        for t, e in c["tags"].items():
            old = v["tags"].get(t)
            if old and old["layer"] != e["layer"]:
                common.fail("%s rev %s tag %s: %s in the index, %s in the candidate: refused" % (c["producer"], c["revision"], t, old["layer"], e["layer"]))
            if old is None or (old["method"] == "inferred" and e["method"] == "inspector"):
                v["tags"][t] = e
                added += 1
        v["tags"] = dict(sorted(v["tags"].items()))
        report.append("%s rev %s: %d tags added or settled" % (c["producer"], c["revision"], added))
    index["versions"].sort(key=lambda v: (str(v["producer"]), v["revision"]))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("candidate")
    p.add_argument("--source", required=True, help="where the plans came from: container tag, wheel, public plans")
    p.add_argument("--gpu", default=None)
    p.add_argument("--probe-set", default=None)
    p.add_argument("--date", default=datetime.date.today().isoformat())
    p.add_argument("--index", default=common.INDEX)
    o = p.parse_args(argv)
    index, cand = common.load(o.index), common.load(o.candidate)
    for line in update(index, cand, {"date": o.date, "source": o.source, "probe_set": o.probe_set, "gpu": o.gpu}):
        print(line)
    common.save(o.index, index)


if __name__ == "__main__":
    main()
