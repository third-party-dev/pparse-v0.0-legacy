"""Tells the encodings apart; reads the binary format and text dumps record by record."""

from __future__ import annotations

import re
import struct
from typing import Any, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow

# Structs of the v2.0.3 source, written little-endian on every released platform.
LEARNER = struct.Struct("<fIiiiIIIi")  # LearnerModelParamLegacy, then int reserved[25]
LEARNER_SIZE = 136
GBTREE_SIZE = 160  # num_trees, num_parallel_tree, reserved[38]
TREE = struct.Struct("<iiiiII")  # TreeParam, then int reserved[31]
TREE_SIZE = 148
NODE_SIZE, STAT_SIZE = 20, 16
GBLINEAR_SIZE = 136
MAX_TEXT = 1 << 26
MAX_LINE = 1 << 20
BOOSTERS = ("gbtree", "dart", "gblinear")

_JSON = re.compile(rb'\s*\{\s*"(learner|Config)"\s*:\s*\{')
_OBJECTIVE = re.compile(rb"[a-z][a-z0-9_]*(:[a-z0-9_]+)?\Z")
_BOOSTER = re.compile(r"booster\[(\d+)\](?::|$)")
_SPLIT = re.compile(r"(\d+):\[(.*)\] yes=(\d+),no=(\d+)(?:,missing=(\d+))?(?:,(.*))?\Z")
_LEAF = re.compile(r"(\d+):leaf=(\[[^\]]*\]|[^,]+)(?:,(.*))?\Z")
_CONDITION = re.compile(r"(.*?)(?:<(-?[\w.+-]+)|:\{([\d,]*)\})\Z")


def _is_param_block(head: bytes) -> bool:
    """The learner struct of a file (its magic is optional), confirmed by the objective string behind it."""
    if len(head) < LEARNER_SIZE + 8:
        return False
    _score, features, classes, extra, metrics, _major, _minor, _targets, _average = LEARNER.unpack_from(head)
    length = struct.unpack_from("<Q", head, LEARNER_SIZE)[0]
    text = head[LEARNER_SIZE + 8 : LEARNER_SIZE + 8 + min(length, 64)]
    return (
        0 < features < 1 << 31 and 0 <= classes < 1 << 24 and extra in (0, 1) and metrics in (0, 1)
        and not any(head[LEARNER.size : LEARNER_SIZE]) and 0 < length <= 64 and _OBJECTIVE.match(text) is not None
    )  # fmt: skip


def classify(head: bytes) -> Optional[str]:
    """The encoding a head announces, or ``None``."""
    if head[:4] == b"binf":
        return "binary"
    if head[:4] == b"bs64":
        return "bs64"
    if head[:2] == b"{L" and re.match(rb"\{L\0{7}(\x07learner|\x06Config)\{", head):
        return "ubjson"
    if _JSON.match(head):
        return "json"
    if head[:10] == b"booster[0]" and re.match(rb"booster\[0\]:?\r?\n0:(\[|leaf=)", head):
        return "text"
    return "binary" if _is_param_block(head) else None


class XgboostState(pparse.State):
    """Base class of XGBoost parser states."""


class Complete(XgboostState, pparse.CompleteState):
    """Terminal state."""


class Start(XgboostState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        source = ctx.parser().source()
        window = SourceWindow(source)
        head = window.read(window.start, 4096)
        kind = classify(head)
        if kind is None:
            if len(head) < LEARNER_SIZE + 72:
                raise ctx.not_enough(LEARNER_SIZE + 72, len(head), "XGBoost header")
            raise pparse.UnsupportedFormatException("not an XGBoost model")
        node._value["format"] = kind
        if kind in ("json", "ubjson"):
            if kind == "json":
                from thirdparty.pparse.lazy.json import configure_pparser
            else:
                from thirdparty.pparse.lazy.ubjson import configure_pparser
            options = dict(allow_nan=True) if kind == "json" else {}  # 2.x writes NaN thresholds for category splits
            node._value["document"] = configure_pparser(**options)(source, kind).new_result_root(parent=node)
            ctx.queue(node._value["document"], required=True)
            ctx._next_state(Complete)
            return pparse.ASCEND
        node._value["regions"] = []
        if kind == "bs64":
            node._value["regions"].append(
                dict(kind="opaque", name="base64 model", offset=0, length=None, evidence="magic bs64; no writer of it is known to be left")
            )
            ctx._next_state(Complete)
            return pparse.ASCEND
        node._value["trees"] = []
        ctx._next_state(TextLine if kind == "text" else BinaryHeader)
        return pparse.AGAIN


# ----- binary format -----
def _region(node: pparse.Node, kind: str, name: str, start: int, end: int) -> None:
    base = SourceWindow(node.ctx().parser().source()).start
    node._value["regions"].append(dict(kind=kind, name=name, offset=start - base, length=end - start, evidence="E5"))


def _string(ctx: Any, at: int, what: str) -> bytes:
    """The u64-prefixed string ``at`` bytes ahead, without moving."""
    length = struct.unpack_from("<Q", ctx.peek_exact(at + 8, what), at)[0]
    if length > MAX_TEXT:
        raise pparse.UnsupportedFormatException(f"implausible {what} length {length}")
    return bytes(ctx.peek_exact(at + 8 + length, what)[at + 8 :])


def _check_extent(ctx: Any, length: int, what: str) -> None:
    window = SourceWindow(ctx.parser().source())
    if length and not window.read(ctx.tell() + length - 1, 1):
        raise ctx.not_enough(length, window.remaining(ctx.tell()) or 0, what)


class BinaryHeader(XgboostState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        magic = 4 if bytes(ctx.peek_exact(4, "XGBoost magic")) == b"binf" else 0
        param = LEARNER.unpack_from(ctx.peek_exact(magic + LEARNER_SIZE, "XGBoost learner parameters"), magic)
        objective = _string(ctx, magic + LEARNER_SIZE, "objective name")
        booster = _string(ctx, magic + LEARNER_SIZE + 8 + len(objective), "booster name").decode("utf-8", "replace")
        if booster not in BOOSTERS:
            raise pparse.UnsupportedFormatException(f"unknown XGBoost booster {booster[:40]!r}")
        names = (
            "base_score", "num_feature", "num_class", "contain_extra_attrs", "contain_eval_metrics", "major_version", "minor_version",
            "num_target", "boost_from_average",
        )  # fmt: skip
        node._value.update(param=dict(zip(names, param)), objective=objective.decode("utf-8", "replace"), booster=booster)
        start = ctx.tell()
        ctx.skip(magic + LEARNER_SIZE + 16 + len(objective) + len(booster))
        _region(node, "structure", "learner parameters", start, ctx.tell())
        ctx._next_state(Linear if booster == "gblinear" else GbtreeParam)
        return pparse.AGAIN


class Linear(XgboostState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        count = struct.unpack_from("<Q", ctx.peek_exact(GBLINEAR_SIZE + 8, "gblinear parameters"), GBLINEAR_SIZE)[0]
        _check_extent(ctx, GBLINEAR_SIZE + 8 + 4 * count, "gblinear weights")
        start = ctx.tell()
        ctx.skip(GBLINEAR_SIZE + 8)
        _region(node, "structure", "gblinear parameters", start, ctx.tell())
        start = ctx.tell()
        node._value["weights"] = dict(offset=start - SourceWindow(ctx.parser().source()).start, count=count)
        ctx.skip(4 * count)
        _region(node, "data", "weights", start, ctx.tell())
        ctx._next_state(Attributes)
        return pparse.AGAIN


class GbtreeParam(XgboostState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        trees, parallel = struct.unpack_from("<ii", ctx.peek_exact(GBTREE_SIZE, "gbtree parameters"))
        if trees < 0:
            raise pparse.UnsupportedFormatException(f"negative XGBoost tree count {trees}")
        node._value["gbtree_param"] = dict(num_trees=trees, num_parallel_tree=parallel)
        start = ctx.tell()
        ctx.skip(GBTREE_SIZE)
        _region(node, "structure", "gbtree parameters", start, ctx.tell())
        ctx._next_state(BinaryTree)
        return pparse.AGAIN


class BinaryTree(XgboostState):
    """One tree per step: parameters, nodes, node statistics. The view reads the records."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        index = len(node._value["trees"])
        if index == node._value["gbtree_param"]["num_trees"]:
            ctx._next_state(TreeInfo)
            return pparse.AGAIN
        _roots, count, deleted, _depth, features, leaf_vector = TREE.unpack_from(ctx.peek_exact(TREE_SIZE, "tree parameters"))
        if count <= 0 or not 0 <= deleted < count:
            raise pparse.UnsupportedFormatException(f"tree {index} claims {count} nodes, {deleted} deleted")
        _check_extent(ctx, TREE_SIZE + count * (NODE_SIZE + STAT_SIZE), f"tree {index}")
        base = SourceWindow(ctx.parser().source()).start
        start = ctx.tell()
        nodes = start + TREE_SIZE
        stats = nodes + count * NODE_SIZE
        node._value["trees"].append(
            dict(
                num_nodes=count, num_deleted=deleted, num_feature=features, size_leaf_vector=leaf_vector, nodes_offset=nodes - base,
                stats_offset=stats - base,
            )
        )
        ctx.skip(TREE_SIZE + count * (NODE_SIZE + STAT_SIZE))
        _region(node, "structure", f"tree{index} parameters", start, nodes)
        _region(node, "data", f"tree{index} nodes", nodes, stats)
        _region(node, "data", f"tree{index} statistics", stats, ctx.tell())
        return pparse.AGAIN


class TreeInfo(XgboostState):
    """Output group per tree, then the tree weights of a dart booster."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        count = len(node._value["trees"])
        dart = node._value["booster"] == "dart" and count > 0
        raw = ctx.peek_exact(4 * count + (8 if dart else 0), "tree_info")
        info = list(struct.unpack_from(f"<{count}i", raw))
        length = 4 * count
        if dart:
            weights = struct.unpack_from("<Q", raw, length)[0]
            if weights != count:
                raise pparse.UnsupportedFormatException(f"{weights} dart weights for {count} trees")
            raw = ctx.peek_exact(length + 8 + 4 * count, "dart weights")
            node._value["weight_drop"] = list(struct.unpack_from(f"<{count}f", raw, length + 8))
            length += 8 + 4 * count
        node._value["tree_info"] = info
        start = ctx.tell()
        ctx.skip(length)
        _region(node, "structure", "tree_info", start, ctx.tell())
        ctx._next_state(Attributes)
        return pparse.AGAIN


class Attributes(XgboostState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        if not node._value["param"]["contain_extra_attrs"]:
            return _finish(node)
        count = struct.unpack("<Q", ctx.peek_exact(8, "attribute count"))[0]
        remaining = SourceWindow(ctx.parser().source()).remaining(ctx.tell() + 8)
        if remaining is not None and count > 1 << 20:
            raise pparse.UnsupportedFormatException(f"implausible XGBoost attribute count {count}")
        node._value.update(attributes={}, attributes_left=count)
        start = ctx.tell()
        ctx.skip(8)
        _region(node, "structure", "attribute count", start, ctx.tell())
        ctx._next_state(Attribute)
        return pparse.AGAIN


class Attribute(XgboostState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        if not node._value["attributes_left"]:
            node._value.pop("attributes_left")
            return _finish(node)
        key = _string(ctx, 0, "attribute name")
        value = _string(ctx, 8 + len(key), "attribute value")
        name = key.decode("utf-8", "replace")
        node._value["attributes"][name] = value.decode("utf-8", "replace")
        node._value["attributes_left"] -= 1
        start = ctx.tell()
        ctx.skip(16 + len(key) + len(value))
        _region(node, "structure", f"attribute {name}", start, ctx.tell())
        return pparse.AGAIN


def _finish(node: pparse.Node) -> object:
    ctx = node.ctx()
    window = SourceWindow(ctx.parser().source())
    rest = window.remaining(ctx.tell())
    if rest:
        node._value["regions"].append(
            dict(kind="opaque", name="after the model", offset=ctx.tell() - window.start, length=rest, evidence="E0")
        )
    ctx._next_state(Complete)
    return pparse.ASCEND


# ----- text dump -----
def _number(text: str) -> Any:
    try:
        return float(text)
    except ValueError:
        raise pparse.UnsupportedFormatException(f"not a number in an XGBoost dump: {text[:40]!r}") from None


class TextLine(XgboostState):
    """One line per step: ``booster[i]:`` opens a tree, any other line is a node of the last one."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        if window.ends_at(ctx.tell()):
            ctx._next_state(Complete)
            return pparse.ASCEND
        start = ctx.tell()
        line = ctx.read_until(b"\n", max_len=MAX_LINE, include=False).decode("utf-8", "replace").strip()
        trees = node._value["trees"]
        heading = _BOOSTER.match(line)
        if heading:
            if int(heading.group(1)) != len(trees):
                ctx.seek(start)
                raise pparse.UnsupportedFormatException(f"XGBoost dump: tree {len(trees)} is missing")
            trees.append(dict(nodes=[]))
        elif line:
            trees[-1]["nodes"].append(self._node(line))
        return pparse.AGAIN

    @staticmethod
    def _node(line: str) -> dict:
        split = _SPLIT.match(line)
        leaf = None if split else _LEAF.match(line)
        if split:
            number, text, yes, no, missing, stats = split.groups()
            entry: dict = dict(id=int(number), yes=int(yes), no=int(no), missing=None if missing is None else int(missing))
            condition = _CONDITION.match(text)
            if condition is None:
                entry.update(feature=text)  # an indicator feature: yes when present
            elif condition.group(3) is not None:
                entry.update(feature=condition.group(1), categories=[int(c) for c in condition.group(3).split(",") if c])
            else:
                entry.update(feature=condition.group(1), threshold=_number(condition.group(2)))
        elif leaf:
            number, text, stats = leaf.groups()
            values = [_number(item) for item in text.strip("[]").split(",") if item.strip()]
            entry = dict(id=int(number), leaf=values if text.startswith("[") else values[0])
        else:
            raise pparse.UnsupportedFormatException(f"unexpected line in an XGBoost dump: {line[:60]!r}")
        for item in (stats or "").split(","):
            key, separator, value = item.partition("=")
            if separator and key in ("gain", "cover"):
                entry[key] = _number(value)
        return entry
