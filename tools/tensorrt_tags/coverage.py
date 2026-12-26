"""How much of the index is known, and how many layers of some plans it names.

    python3 coverage.py [PLAN...] [--index INDEX]

Per version: tags from the inspector, inferred tags, and whether it shares another's table. Per plan: its version, whether the index has it
("tags of TensorRT <version> are not known" otherwise), and the share of its layers whose tag is named."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("plans", nargs="*")
    p.add_argument("--index", default=common.INDEX)
    o = p.parse_args(argv)
    index = common.load(o.index)
    tables = {}
    for v in index["versions"]:
        key = (v["producer"], v["revision"])
        if v.get("shares"):
            print("%-12s rev %-4s shares %s rev %s" % (v["producer"], v["revision"], *v["shares"]))
            continue
        tables[key] = v["tags"]
        methods = [e["method"] for e in v["tags"].values()]
        print("%-12s rev %-4s %3d tags: %d inspector, %d inferred" % (v["producer"], v["revision"], len(methods), methods.count("inspector"), methods.count("inferred")))
    for v in index["versions"]:
        if v.get("shares"):
            tables[(v["producer"], v["revision"])] = tables[tuple(v["shares"])]
    for plan in o.plans:
        key = common.version(plan)
        try:
            found, _ = common.layers(plan)
        except common.NoGraph as e:
            print("%s: %s rev %s, no layers: %s" % (plan, key[0] or "(raw plan)", key[1], e))
            continue
        tags = tables.get(key)
        if tags is None:
            print("%s: tags of TensorRT %s (revision %s) are not known; %d layers" % (plan, key[0] or "(raw plan)", key[1], len(found)))
            continue
        named = sum(common.tag(t) in tags for _, t, _ in found)
        print("%s: %s rev %s, %d of %d layers named" % (plan, key[0], key[1], named, len(found)))


if __name__ == "__main__":
    main()
