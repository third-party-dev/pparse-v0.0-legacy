"""LightGBM text model states: one header or trailer line per step, one tree block per node."""

from __future__ import annotations

from typing import Any

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow, source_window

MAX_LINE = 1 << 24
MAX_TREE = 1 << 26
INT_ARRAYS = (
    "split_feature", "decision_type", "left_child", "right_child", "leaf_count", "internal_count",
    "cat_boundaries", "cat_threshold", "num_features", "leaf_features",
)
FLOAT_ARRAYS = (
    "split_gain", "threshold", "leaf_value", "leaf_weight", "internal_value", "internal_weight",
    "leaf_const", "leaf_coeff",
)
INT_SCALARS = ("num_leaves", "num_cat", "is_linear")
TREE_KEYS = INT_ARRAYS + FLOAT_ARRAYS + INT_SCALARS + ("shrinkage",)


class LightGbmState(pparse.State):
    """Base class of LightGBM parser states."""


class Complete(LightGbmState, pparse.CompleteState):
    """Terminal state."""


def read_line(ctx: Any) -> str:
    """One line without its ending; nothing moves until the newline is there."""
    raw = ctx.read_until(b"\n", max_len=MAX_LINE, include=False)
    return raw.rstrip(b"\r").decode("utf-8", errors="replace")


def number(text: str, kind: Any) -> Any:
    try:
        return kind(text)
    except ValueError:
        raise pparse.UnsupportedFormatException(f"not a LightGBM number: {text[:40]!r}") from None


class Signature(LightGbmState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        if read_line(ctx) != "tree":
            raise pparse.UnsupportedFormatException("not a LightGBM text model (first line is not 'tree')")
        node._value.update(header={}, regions=[])
        ctx._next_state(HeaderLine)
        return pparse.AGAIN


class HeaderLine(LightGbmState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        line = read_line(ctx)
        header = node._value["header"]
        if line:
            key, separator, value = line.partition("=")
            header[key] = value if separator else True
            return pparse.AGAIN
        if "tree_sizes" not in header or "max_feature_idx" not in header:
            raise pparse.UnsupportedFormatException("LightGBM header lacks tree_sizes or max_feature_idx")
        sizes = [number(x, int) for x in header["tree_sizes"].split()]
        if any(not 0 < size <= MAX_TREE for size in sizes):
            raise pparse.UnsupportedFormatException("LightGBM tree size out of range")
        _data, start, _size = source_window(ctx.parser().source())
        node._value.update(
            version=header.get("version"), tree_sizes=sizes, trees_offset=ctx.tell() - start, trees=[]
        )
        ctx._next_state(NextTree)
        return pparse.AGAIN


class NextTree(LightGbmState):
    """Create one unloaded node per ``tree_sizes`` entry and step over its bytes."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        index = len(node._value["trees"])
        if index == len(node._value["tree_sizes"]):
            ctx._next_state(EndOfTrees)
            return pparse.AGAIN
        size = node._value["tree_sizes"][index]
        window = SourceWindow(ctx.parser().source())
        position = ctx.tell()
        if not window.read(position + size - 1, 1):
            raise ctx.not_enough(size, window.remaining(position) or 0, f"LightGBM tree {index}")
        child = ctx.parser().new_node(node, reader=window.data.open(position), length=size, value={}, state=TreeBlock)
        node._value["trees"].append(child)
        ctx.queue(child)
        ctx.skip(size)
        return pparse.AGAIN


class TreeBlock(LightGbmState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        lines = ctx.read_exact(ctx.left(), "LightGBM tree block").decode("utf-8", errors="replace").splitlines()
        if not lines or not lines[0].startswith("Tree="):
            raise pparse.UnsupportedFormatException("LightGBM tree block does not start with 'Tree='")
        tree: dict = {"index": number(lines[0][5:], int)}
        for line in lines[1:]:
            key, separator, value = line.partition("=")
            if not separator:
                if key:
                    raise pparse.UnsupportedFormatException(f"LightGBM tree line without '=': {key[:40]!r}")
                continue
            if key in INT_ARRAYS:
                tree[key] = [number(x, int) for x in value.split()]
            elif key in FLOAT_ARRAYS:
                tree[key] = [number(x, float) for x in value.split()]
            elif key in INT_SCALARS:
                tree[key] = number(value, int)
            elif key == "shrinkage":
                tree[key] = number(value, float)
            else:
                tree.setdefault("unknown", {})[key] = value
        if "num_leaves" not in tree or "leaf_value" not in tree:
            raise pparse.UnsupportedFormatException("LightGBM tree lacks num_leaves or leaf_value")
        node._value = tree
        ctx._next_state(Complete)
        return pparse.ASCEND


class EndOfTrees(LightGbmState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        line = read_line(ctx)
        if line == "":
            return pparse.AGAIN
        if line != "end of trees":
            raise pparse.UnsupportedFormatException("LightGBM 'end of trees' not found where tree_sizes ends")
        node._value["section"] = ""
        ctx._next_state(TrailerLine)
        return pparse.AGAIN


class TrailerLine(LightGbmState):
    """``feature_importances:``, ``parameters:``, ``parser:`` blocks and ``pandas_categorical:``.

    The text has no end marker after ``end of parameters`` (two optional blocks may follow), so the
    model is complete at the end of the data once that line has been read.
    """

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        value = node._value
        window = SourceWindow(ctx.parser().source())
        if window.ends_at(ctx.tell()):
            if "end of parameters" not in value.get("closed", []):
                raise ctx.not_enough(1, 0, "LightGBM parameters block")
            value.pop("section", None)
            value.pop("closed", None)
            ctx._next_state(Complete)
            return pparse.ASCEND
        line = read_line(ctx)
        section = value["section"]
        if line in ("feature_importances:", "parameters:", "parser:"):
            value["section"] = line[:-1]
            value.setdefault(line[:-1], [] if line == "parser:" else {})
        elif line.startswith("end of "):
            value["section"] = ""
            value.setdefault("closed", []).append(line)
        elif section == "parser":
            value["parser"].append(line)
        elif not line:
            pass
        elif line.startswith("pandas_categorical:"):
            value["pandas_categorical"] = line.partition(":")[2]
        elif section == "parameters":
            key, _, setting = line.strip("[]").partition(":")
            value["parameters"][key] = setting.strip()
        elif section == "feature_importances":
            key, _, count = line.rpartition("=")
            value["feature_importances"][key] = number(count, int)
        else:
            raise pparse.UnsupportedFormatException(f"unexpected LightGBM trailer line: {line[:40]!r}")
        return pparse.AGAIN
