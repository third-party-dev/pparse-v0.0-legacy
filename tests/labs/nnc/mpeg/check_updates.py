"""Decode the ISO/IEC 15938-18 edition 2 incremental streams, giving model shapes and earlier updates.

usage: check_updates.py DIR shapes.json [run substring]
DIR holds the UC10* and UC14A* streams; shapes.json comes from shapes.py. A stream passes when every data
unit ends on its terminating bin; there are no reference values to compare with.
"""
import collections
import glob
import json
import re
import sys
import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.nnr import NNR
shapes = json.load(open(sys.argv[2]))
runs = collections.defaultdict(list)
for p in sorted(glob.glob(sys.argv[1] + "/*.nctm")):
    n = p.split("bitstreams_ed2__")[-1][:-5]
    if not n.startswith(("UC10", "UC14A")):
        continue
    run = re.sub(r"_epoch_\d+", "", re.sub(r"_(center|client\d)$", "", n))
    runs[run].append((n, p))
total, why, streams = collections.Counter(), collections.Counter(), collections.Counter()
for run, files in sorted(runs.items()):
    if len(sys.argv) > 3 and sys.argv[3] not in run:
        continue
    key = "UC14A_vgg16" if run.startswith("UC14A") else "_".join(run.split("_")[:2]) if "mobilenet" not in run else "UC10_mobilenet_v2"
    views = []
    for n, p in files:
        v = NNR().open_fpath(p)
        v.use_shapes(shapes[key])
        views.append((n, v))
    c = collections.Counter()
    for n, v in views:
        role = n.rsplit("_", 1)[1] if re.search(r"_(center|client\d)$", n) else ""
        v.use_earlier([o for m, o in views if o is not v and m.endswith(role)])
        good = bad = 0
        for unit, _, _ in v.data_units():
            try:
                v.unit_values(unit["index"]); good += 1
            except pparse.UnsupportedFormatException as e:
                bad += 1; why[str(e)[:90]] += 1
        c["ok"] += good; c["bad"] += bad
        streams["all" if good and not bad else "some" if good else "none" if bad else "no data unit"] += 1
    total += c
    print(run, dict(c), flush=True)
print(dict(total), dict(streams))
for k, n in why.most_common():
    print(n, k)
