"""Multi-volume RAR sets: volume names, the scanner claim, and joining the volumes' listings.

Names (both generations)::

    new:  base.part1.rar, base.part2.rar, ...      (any zero padding: part01, part001)
    old:  base.rar, base.r00, base.r01, ... base.r99, base.s00, ...

Each volume is a complete archive of its own (signature, main header, blocks, end header)
and is parsed on its own. A file that does not fit is cut: its header in the first volume
says "continues in the next volume", and the next volume repeats the header ("continued from
the previous volume") in front of the next piece. ``join`` puts the pieces together into
logical files.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import Claim, Listing

MODULE = "thirdparty.pparse.lazy.rar"
RESULT_KEY = "rar"

_NEW = re.compile(r"^(?P<base>.*)\.part(?P<n>\d+)\.rar$", re.IGNORECASE)
_OLD = re.compile(r"^(?P<base>.*)\.(?P<letter>[r-z])(?P<n>\d\d)$", re.IGNORECASE)
_FIRST_OLD = re.compile(r"^(?P<base>.*)\.rar$", re.IGNORECASE)


def volume_key(name: str) -> Optional[Tuple[str, str, int]]:
    """``(base, scheme, number)`` for a volume file name, numbers from 1; ``None`` for other names."""
    m = _NEW.match(name)
    if m:
        return (m.group("base"), "new", int(m.group("n"))) if int(m.group("n")) >= 1 else None
    m = _OLD.match(name)
    if m:
        return m.group("base"), "old", 2 + (ord(m.group("letter").lower()) - ord("r")) * 100 + int(m.group("n"))
    m = _FIRST_OLD.match(name)
    if m:
        return m.group("base"), "old", 1
    return None


def volume_sets(names: Iterable[str]) -> List[Dict[str, Any]]:
    """The volume sets among ``names``: ``{"first": name, "members": {number: name}, "missing": [number]}``.

    ``members`` are the volumes after the first, up to the first gap; ``missing`` names the
    gap when volumes with higher numbers exist. A single file is not a set.
    """
    groups: Dict[Tuple[str, str], Dict[int, str]] = {}
    for name in sorted(names):
        key = volume_key(name)
        if key is not None:
            groups.setdefault(key[:2], {}).setdefault(key[2], name)
    out = []
    for (_base, _scheme), numbered in sorted(groups.items()):
        if 1 not in numbered or len(numbered) < 2:
            continue
        members: Dict[int, str] = {}
        number = 2
        while number in numbered:
            members[number] = numbered[number]
            number += 1
        missing = [number] if any(n > number for n in numbered) else []
        out.append({"first": numbered[1], "members": members, "missing": missing})
    return out


def claim(listing: Listing) -> Iterator[Claim]:
    """Claim the later volumes of each set for its first volume (the anchor)."""
    entries = {e.name: e for e in listing.entries if not e.is_group and MODULE in e.matches}
    for found in volume_sets(entries):
        if not found["members"]:
            continue
        members = {f"vol{number}": entries[name].path for number, name in found["members"].items()}
        options = {"missing_volumes": list(found["missing"])} if found["missing"] else {}
        yield Claim(MODULE, entries[found["first"]].path, members, frozenset(), options=options)


def member_volumes(extraction: Any) -> List[Any]:
    """The later volumes handed to a group extraction, in volume order."""
    members = getattr(extraction, "members", None)
    if not callable(members):
        return []
    found = []
    for role, member in dict(members()).items():
        m = re.match(r"^vol(\d+)$", role)
        if m:
            found.append((int(m.group(1)), member))
    return [member for _number, member in sorted(found, key=lambda item: item[0])]


def _piece_cut(v: Dict[str, Any]) -> bool:
    return v.get("status") == "partial" or v.get("known_packed", 0) < v.get("packed_size", 0)


def _status(f: Dict[str, Any], cut: bool) -> str:
    if f["kind"] == "dir":
        return "dir"
    if cut:
        return "partial"
    if f["encrypted"]:
        return "encrypted"
    if f["method"] != 0:
        # A compressed file in one piece has the status its volume gave it (ok when its run decodes).
        return f["status"] if len(f["pieces"]) == 1 and f["status"] in ("ok", "empty") else "unsupported"
    return "empty" if f["size"] == 0 else "ok"


def join(volumes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Logical files from the root values of the volumes of a set, in order.

    Each file is a copy of its (last) header's entry value plus ``pieces``
    (``[{"volume", "index", "packed_size", "known_packed"}]``) and a status: the entry
    statuses, or ``missing`` (with ``reason``) when a piece lies in a volume that is not there.
    """
    files: List[Dict[str, Any]] = []
    open_file: Optional[Dict[str, Any]] = None
    cut = False
    from thirdparty.pparse.lazy.rar.container import loaded

    for number, root in enumerate(volumes):
        if not isinstance(root, dict):
            continue
        for node in root.get("entries", []):
            v = loaded(node, "name")
            if not isinstance(v, dict) or "name" not in v or v["kind"] == "service":
                continue
            piece = {"volume": number, "index": v["index"], "packed_size": v["packed_size"], "known_packed": v["known_packed"]}
            if v["split_before"] and open_file is not None and open_file["name"] == v["name"]:
                pieces = open_file["pieces"] + [piece]
                open_file.update(v)
                open_file["pieces"] = pieces
                f = open_file
                cut = cut or _piece_cut(v)
            else:
                if open_file is not None:
                    open_file.update({"status": "missing", "reason": "continues in a volume that is not here"})
                f = dict(v)
                f["pieces"] = [piece]
                f["reason"] = None
                f["starts_earlier"] = bool(v["split_before"])
                files.append(f)
                cut = _piece_cut(v)
            f["packed_size"] = sum(p["packed_size"] for p in f["pieces"])
            f["known_packed"] = sum(p["known_packed"] for p in f["pieces"])
            if v["split_after"]:
                open_file = f
                f["status"] = "partial"
                continue
            open_file = None
            if f["starts_earlier"]:
                f.update({"status": "missing", "reason": "starts in an earlier volume"})
            else:
                f["status"] = _status(f, cut)
    if open_file is not None:
        open_file.update({"status": "missing", "reason": "continues in a volume that is not here"})
    return files


def volume_roots(extraction: Any, load: bool = True) -> List[Tuple[Any, pparse.Node]]:
    """``(extraction, root node)`` of every volume reachable from ``extraction``, the first volume first."""
    from thirdparty.pparse.lazy.rar.container import rar_root

    out = [(extraction, rar_root(extraction, load))]
    for member in member_volumes(extraction):
        out.append((member, rar_root(member, load)))
    return out
