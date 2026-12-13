"""Compare two manifests written by xml_baseline_plugin (TASK-83).

    python3 tests/labs/xml_baseline/compare.py BEFORE.json AFTER.json [STABLE.json]

A test present in only one manifest is listed as added or removed, not as a mismatch. With a
third manifest (a second run of the unchanged tree), tests whose digests differ between the two
unchanged runs are reported as unstable and left out of the comparison.
"""

from __future__ import annotations

import json
import sys


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as fobj:
        data = json.load(fobj)
    data.pop("_meta", None)
    return data


def key(entry: dict) -> tuple:
    return tuple(d["sha256"] for d in entry["xml"]), entry["dump"]


def main() -> int:
    before, after = load(sys.argv[1]), load(sys.argv[2])
    unstable = set()
    if len(sys.argv) > 3:
        again = load(sys.argv[3])
        unstable = {t for t in before if t in again and key(before[t]) != key(again[t])}
    common = sorted(set(before) & set(after) - unstable)
    differ = [t for t in common if key(before[t]) != key(after[t])]
    docs = sum(len(before[t]["xml"]) for t in common)
    dumps = sum(1 for t in common if before[t]["dump"])
    print(f"compared {len(common)} tests ({docs} XML documents, {dumps} dumps); unstable {len(unstable)}; "
          f"added {len(set(after) - set(before))}; removed {len(set(before) - set(after))}; different {len(differ)}")
    for test in differ:
        print("DIFFERENT", test)
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
