"""The reliable method (a GPU host): tags named from the engine inspector of trtexec.

    python3 inspector.py --out CANDIDATE.json PLAN:LAYERS.json...

LAYERS.json is what ``trtexec --profilingVerbosity=detailed --exportLayerInfo=LAYERS.json`` writes for the plan: ``{"Layers": [{"Name",
"LayerType", ...}]}`` (or a bare list). A layer record of the plan and an inspector row are joined by name; a name the inspector gives twice, or
not at all, is not joined. A tag is named when all of its joined layers have one LayerType; else it is unsettled, with what was seen."""

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def rows(path):
    data = common.load(path)
    layers = data.get("Layers", []) if isinstance(data, dict) else data
    by_name = collections.defaultdict(list)
    for row in layers:
        if isinstance(row, dict) and isinstance(row.get("Name"), str):
            by_name[row["Name"]].append(row.get("LayerType"))
        elif isinstance(row, str):  # --profilingVerbosity=layer_names_only
            by_name[row].append(None)
    return by_name


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("pairs", nargs="+", metavar="PLAN:LAYERS.json")
    p.add_argument("--out", required=True)
    p.add_argument("--arch", default=None, help="the GPU architecture the plans were built for (sm_80, ...)")
    o = p.parse_args(argv)
    seen = collections.defaultdict(lambda: collections.defaultdict(list))
    unjoined = collections.Counter()
    for pair in o.pairs:
        plan, _, info = pair.rpartition(":")
        key = common.version(plan)
        try:
            found, whole = common.layers(plan)
        except common.NoGraph as e:
            common.fail("%s: %s" % (plan, e))
        if not whole:
            common.fail("%s: the walk does not reach the trailer: the format changed, open a parser issue before going on" % plan)
        by_name = rows(info)
        for name, t, _ in found:
            types = by_name.get(name, [])
            if len(types) != 1 or not types[0]:
                unjoined[key] += 1
                continue
            seen[key][t].append((os.path.basename(plan), name, types[0]))
    out = []
    for (producer, revision), tags in sorted(seen.items(), key=str):
        table, unsettled = {}, {}
        for t, found in sorted(tags.items()):
            types = sorted({x for *_, x in found})
            evidence = ["%s: layer %s" % (plan, name) for plan, name, _ in found[:5]]
            if len(types) == 1:
                table[common.tag(t)] = {"layer": types[0], "method": "inspector", "observations": len(found), "evidence": evidence}
            else:
                unsettled[common.tag(t)] = {"seen": types, "observations": len(found), "evidence": evidence}
        out.append({"producer": producer, "revision": revision, "arch": o.arch, "plans": sorted({r[0] for f in tags.values() for r in f}), "tags": table, "unsettled": unsettled, "unjoined": unjoined[(producer, revision)]})
    common.save(o.out, {"format": 1, "method": "inspector", "candidates": out})
    for c in out:
        print("%s rev %s: %d tags named, %d unsettled, %d layers not joined" % (c["producer"], c["revision"], len(c["tags"]), len(c["unsettled"]), c["unjoined"]))


if __name__ == "__main__":
    main()
