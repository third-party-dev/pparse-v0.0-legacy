"""A prototype interpreter of declarative layout descriptors (yannt-0fu5 spike; docs/notes/rust-plans/PLAN-layouts.md).

A descriptor is data (JSON here, CBOR in a bundle later): a magic, header fields, a switch on a field, defaults,
checks, and parts in order. ``read(descriptor, data)`` gives what a plugin would put in the store: the root's value
as (name, value) pairs, and the parts as (kind, offset, size, value, open). The real interpreter would live in
pparse-sdk and run in a generic ``layout`` plugin whose profiles are descriptors; this one exists to show that a
parser can be re-expressed, and is compared with the HEF plugin by tests/test_layout.py.
"""

import re


class Stop(Exception):
    """The plugin's own outcomes: ``bad``, ``unsupported`` or ``cut``, with its message."""

    def __init__(self, kind, message, root=None):
        super().__init__(message)
        self.kind, self.message, self.root = kind, message, root


_TOKEN = re.compile(r"\s*(?:(\d+)|([A-Za-z_][A-Za-z_0-9]*)|(\|\||&&|==|!=|<=|>=|[-+*/<>()]))")
_LEVELS = [("||",), ("&&",), ("==", "!=", "<", ">", "<=", ">="), ("+", "-"), ("*", "/")]


def evaluate(expr, env):
    """Integers, names, + - * /, comparisons, && and ||: all that the descriptors needed so far."""
    tokens, at = [], 0
    while at < len(expr.rstrip()):
        m = _TOKEN.match(expr, at)
        if not m:
            raise ValueError("cannot read %r at %d" % (expr, at))
        tokens.append(int(m.group(1)) if m.group(1) else m.group(2) or m.group(3))
        at = m.end()
    pos = [0]

    def peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def take():
        pos[0] += 1
        return tokens[pos[0] - 1]

    def atom():
        t = take()
        if t == "(":
            v = level(0)
            take()
            return v
        if t == "-":
            return -atom()
        if isinstance(t, int):
            return t
        return env[t]

    def level(n):
        if n == len(_LEVELS):
            return atom()
        v = level(n + 1)
        while peek() in _LEVELS[n]:
            op, w = take(), level(n + 1)
            v = {"||": lambda: int(bool(v or w)), "&&": lambda: int(bool(v and w)), "==": lambda: int(v == w), "!=": lambda: int(v != w),
                 "<": lambda: int(v < w), ">": lambda: int(v > w), "<=": lambda: int(v <= w), ">=": lambda: int(v >= w),
                 "+": lambda: v + w, "-": lambda: v - w, "*": lambda: v * w, "/": lambda: v // w}[op]()
        return v

    return level(0)


def read(d, data):
    big = d.get("endian") == "big"

    def get(at, width):
        if at + width > len(data):
            raise Stop("cut", d["cut"])
        return data[at:at + width]

    def number(at, width):
        return int.from_bytes(get(at, width), "big" if big else "little")

    magic = d.get("magic")
    if magic:
        want = bytes.fromhex(magic["hex"])
        if get(magic["at"], len(want)) != want:
            raise Stop("bad", magic["else"])
    root, env = [], {"file_end": len(data)}

    def fields(spec, start=None):
        at = start
        for f in spec:
            place = f.get("at", at)
            value = get(place, f["width"]) if f.get("type") == "bytes" else number(place, f["width"])
            root.append((f["name"], value))
            env[f["name"]] = value
            at = place + f["width"]

    fields(d.get("fields", []))
    sw = d.get("switch")
    if sw:
        case = sw["cases"].get(str(env[sw["on"]]))
        if case is None:
            raise Stop("unsupported", sw["else"]["unsupported"], root)
        env["length"] = case["length"]
        get(0, case["length"])
        fields(case.get("fields", []), case.get("from"))
    for k, v in d.get("defaults", {}).items():
        env.setdefault(k, v)
    check = d.get("check")
    if check and evaluate(check["if"], env):
        raise Stop("bad", check["bad"])
    parts, env["end"] = [], 0
    for p in d.get("parts", []):
        at, size = evaluate(p["at"], env), evaluate(p["size"], env)
        if size <= 0 and not p.get("always"):
            continue
        get(at, size)
        value = [("name", p["kind"])] if p.get("named", True) else None
        parts.append((p["kind"], at, size, value, tuple(p["open"]) if "open" in p else None))
        env["end"] = at + size
    return root, parts
