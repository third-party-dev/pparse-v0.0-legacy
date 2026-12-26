"""Solve the layouts of RKNN weights from converted probes (yannt-jtxy).

    python3 solve.py CONVERTED_DIR --out SOLVED.json [--platform NAME]

CONVERTED_DIR has, for each target platform, the ``.rknn`` files that convert.py made from the probes, and their probes.json (with the
platform and toolkit version added). Each file is read with ppnxt and yanntnxt: its weight's stored bytes. The digits of all the probes of one
shape give, for each stored element, the logical index it holds. Then one rule of analytics/npu_layout.py is looked for that does, for every
shape of one (platform, dtype, operator), put every logical element where it was found, and that gives the number of the stored elements. The
operator is what the analytic says that reads the weight (rknn.reader_kind), from the graph in the file.
If several do, the shapes do not tell them apart; the first in a fixed order is reported with the count of the others."""

import argparse
import collections
import glob
import itertools
import json
import math
import multiprocessing
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tensorrt_tags"))
import common  # noqa: E402  (session and file helpers)

BLOCKS = [1, 2, 4, 8, 16, 32, 64]
UNPACK = {"F16": "e", "I8": "b", "U8": "B", "F32": "f", "I16": "h"}


def stored(path, name="weight"):
    """(dtype, logical shape in the file, the stored elements as numbers, what reads it) of the probe's weight. The index is not used."""
    from thirdparty.yanntnxt.analytics import rknn

    rknn._LAYOUTS[:] = [[]]
    s = common.session()
    r = s.want(path, "mlmodel:tensors")
    t = next((t for t in r.get("result", {}).get("tensors", []) if t["name"] == name), None)
    if t is None:
        raise ValueError("no weight in the file (%s)" % [p["message"] for p in r.get("problems", [])][:2])
    where, width = (t.get("format") or {}).get("stored"), struct.calcsize(UNPACK[t["dtype"]])
    if where is None:
        raise ValueError("its bytes are not in a layout of the NPU")
    n = where["nbytes"] // width
    fake = {"dtype": t["dtype"], "shape": [n], "parameters": n, "nbytes": n * width, "data": {"path": where["path"], "encoding": "raw"}}
    values = struct.unpack("<%d%s" % (n, UNPACK[t["dtype"]]), bytes(s.weights.elements(fake, 0, n, False)[1]))
    return t["dtype"], t["shape"], list(values), t["format"].get("reader") or "nothing"


def numbers(dtype, values, count, digit, base):
    """The stored values as the numbers of the probe. The file does not say how a weight is quantized; for a layer from 0 to its largest number
    the scale is this by 255, with -128 for 0. A wrong guess is seen: then not every index is found."""
    if dtype != "I8":
        return values
    largest = max(i // base**digit % base for i in range(count)) + 1
    return [(v + 128) * largest / 255 for v in values]


def attempt(path):
    """What ``stored`` gives, or the reason why not."""
    try:
        return stored(path)
    except ValueError as x:
        return str(x)


def found_map(shape, probes):
    """For each stored element: the logical index its digits say, or None for padding; raise if an element is nowhere. Padding that is no zero
    can look like an index, so an index can be in more than one place."""
    n = len(probes[0][2])
    index: list = [0] * n
    for digit, base, values in probes:
        if len(values) != n:
            raise ValueError("the probes of one shape were stored in different sizes")
        for at, v in enumerate(values):
            q = int(round(v)) - 1 if v == v else -1
            index[at] = None if index[at] is None or not 0 <= q < base else index[at] + q * base**digit
    if not set(range(math.prod(shape))) <= set(index):
        raise ValueError("the stored elements are not all logical elements")
    return index


def ends(block):
    """What the last block of an axis can be."""
    yield None
    for m in BLOCKS:
        if m < block:
            yield m
    for m in BLOCKS[1:]:
        if 2 * m < block:
            yield [s for s in BLOCKS if m <= s <= block]


def candidates(shapes):
    """The rules that give the number of stored elements of every shape. ``shapes``: [(logical shape, stored elements)]."""
    from thirdparty.yanntnxt.analytics.npu_layout import Rule

    axes = [(b, e) for b in BLOCKS for e in ends(b)]
    order = ["K1", "C1", "K2", "C2"]
    tokens = order + ["R%d" % i for i in range(len(shapes[0][0]) - 2)]
    sizes = [Rule(k2, c2, tokens, k_last, c_last, align=a) for a in (1, 8, 16, 32, 64) for (k2, k_last), (c2, c_last) in itertools.product(axes, axes)]
    sizes = [r for r in sizes if all(r.count(s) == n for s, n in shapes)]
    # Blocks first, then the kernel, then what is inside of a block: the order that is tried first is the one reported.
    want = {t: i for i, t in enumerate(["K1", "C1"] + tokens[4:] + ["K2", "C2"])}
    orders = sorted(itertools.permutations(tokens), key=lambda o: [want[t] for t in o])
    for o in orders:
        for flip in (False, True) if len(tokens) > 4 else (False,):
            for r in sizes:
                rule = Rule(r.k2, r.c2, list(o), r.k_last, r.c_last, flip, r.align)
                if rule.fits(shapes[0][0]):
                    yield rule


def holds(rule, shape, mapping):
    """Whether the rule has every logical element where the probes found it."""
    from thirdparty.yanntnxt.analytics.npu_layout import places

    return all(mapping[at] == flat for flat, at in enumerate(places(rule, shape)))


def solve(shapes):
    """The rules that hold for all shapes. ``shapes``: [(logical shape, mapping)]."""
    # A small shape with a kernel and several blocks tells most rules apart.
    shapes = sorted(shapes, key=lambda x: (min(x[0][:2]) < 3, math.prod(x[0])))
    good = list(candidates([(s, len(m)) for s, m in shapes]))
    for shape, mapping in shapes:
        good = [r for r in good if holds(r, shape, mapping)]
        if len(good) < 2:
            break
    return [r for r in good if all(holds(r, s, m) for s, m in shapes)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("converted")
    p.add_argument("--out", required=True)
    p.add_argument("--platform")
    p.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    o = p.parse_args(argv)
    probes = collections.defaultdict(list)
    refused = collections.Counter()
    for file in sorted(glob.glob(os.path.join(o.converted, "**", "probes*.json"), recursive=True)):
        with open(file) as f:
            for e in json.load(f):
                if o.platform and e["platform"] != o.platform:
                    continue
                if e.get("rknn"):
                    probes[(e["toolkit"], e["platform"], e["dtype"], e["operator"], tuple(e["shape"]))].append((os.path.join(os.path.dirname(file), e["rknn"]), e))
                else:
                    refused[(e["toolkit"], e["platform"], e["dtype"], e["operator"], e.get("error", "?"))] += 1
    paths = [f for files in probes.values() for f, _ in files]
    if o.jobs > 1:
        with multiprocessing.Pool(o.jobs) as pool:
            contents = dict(zip(paths, pool.map(attempt, paths, chunksize=8)))
    else:
        contents = {f: attempt(f) for f in paths}
    groups = collections.defaultdict(list)
    for (toolkit, platform, dtype, operator, shape), files in sorted(probes.items()):
        # A product of matrices becomes a convolution with a kernel of 1, whose weight is transposed.
        entry = {"shape": list(shape), "probes": [os.path.basename(f) for f, _ in files]}
        try:
            wrong = next((contents[f] for f, _ in files if isinstance(contents[f], str)), None)
            if wrong:
                raise ValueError(wrong)
            read = [(e["digit"], e["base"], contents[f]) for f, e in files]
            stored_dtype, logical = read[0][2][0], list(read[0][2][1])
            if any((r[0], list(r[1])) != (stored_dtype, logical) for _, _, r in read):
                raise ValueError("the probes of one shape were stored differently")
            mapping = found_map(logical, [(d, b, numbers(stored_dtype, r[2], math.prod(logical), d, b)) for d, b, r in read])
            if operator == "matmul":
                c, k = shape
                mapping = [None if i is None or i >= k * c else i % k * c + i // k for i in mapping]
            entry.update(stored_dtype=stored_dtype, logical=logical, stored=len(mapping), operator=operator)
        except ValueError as x:
            entry["error"], mapping, read = str(x), None, []
        groups[(toolkit, platform, dtype, read[0][2][3] if read else operator)].append((entry, mapping))
    solved = []
    for (toolkit, platform, dtype, operator), shapes in sorted(groups.items()):
        entry = {"toolkit": toolkit, "platform": platform, "dtype": dtype, "operator": operator, "shapes": [e for e, _ in shapes], "rule": None}
        read = [(e["logical"], m) for e, m in shapes if m is not None]
        entry["read"] = len(read)
        if read:
            good = solve(read)
            entry["dtype"] = next(e["stored_dtype"] for e, m in shapes if m is not None)
            if good:
                entry.update(rule=good[0].as_dict(), equivalent=len(good) - 1)
            else:
                entry["error"] = "no rule holds for all shapes"
        solved.append(entry)
        print("%s %s %s %s: %d of %d shapes read, %s" % (toolkit, platform, entry["dtype"], operator, len(read), len(shapes), entry["rule"] and "%s (%d others)" % (entry["rule"], entry["equivalent"]) or entry.get("error")))
    common.save(o.out, {"format": 2, "solved": solved, "refused": [list(k) + [n] for k, n in sorted(refused.items())]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
