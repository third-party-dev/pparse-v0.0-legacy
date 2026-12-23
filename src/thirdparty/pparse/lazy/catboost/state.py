"""``CBM1`` + size-prefixed FlatBuffers core + optional size-prefixed model parts."""

from __future__ import annotations

from typing import Any

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import configure_pparser as flatbuffers
from thirdparty.pparse.lib.derive import SourceWindow

MAGIC = b"CBM1"
CTR_PART = "static_provider_v1"
MAX_CTR_TABLES = 1 << 20


class CatBoostState(pparse.State):
    """Base class of CatBoost parser states."""


class Complete(CatBoostState, pparse.CompleteState):
    """Terminal state."""


def plain(value: Any) -> Any:
    """Follow flatbuffers nodes down to plain values (nodes must be loaded)."""
    while isinstance(value, pparse.Node):
        value = value.value
    return value


def load_size(ctx: Any, what: str) -> int:
    """Upstream ``SaveSize``: u32, or ``0xffffffff`` then u64."""
    size = ctx.peek_int("u32")
    if size != 0xFFFFFFFF:
        ctx.skip(4)
        return size
    ctx.peek_exact(12, what)
    ctx.skip(4)
    return ctx.read_u64()


def embed(node: pparse.Node, label: str, length: int, schema: str) -> pparse.Node:
    """Queue a flatbuffers parse of the next ``length`` bytes (as a child extraction) and step over them."""
    ctx = node.ctx()
    source = ctx.parser().source()
    window = SourceWindow(source)
    position = ctx.tell()
    if length < 8:
        raise pparse.UnsupportedFormatException(f"CatBoost {label} is too short for a FlatBuffers buffer")
    if not window.read(position + length - 1, 1):
        raise ctx.not_enough(length, window.remaining(position) or 0, f"CatBoost {label}")
    child = pparse.BytesExtraction.child_of(
        source, f"{source.name()}/{label}", pparse.Range(window.data.open(position), length)
    )
    parser = flatbuffers(
        pkg_namespace="thirdparty.pparse.data",
        relative_path=f"fbs/catboost/{schema}.json",
        required_children=True,
    )(child, "flatbuffers")
    root = parser.new_result_root(parent=node)
    ctx.queue(root, required=True)
    ctx.skip(length)
    return root


class Header(CatBoostState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        head = bytes(ctx.peek_exact(8, "CatBoost header"))
        if head[:4] != MAGIC:
            raise pparse.UnsupportedFormatException("not a CatBoost model (no CBM1 magic)")
        if head[4:] == b"\xff\xff\xff\xff":
            ctx.peek_exact(16, "CatBoost header")
        ctx.skip(4)
        start = ctx.tell()
        size = load_size(ctx, "CatBoost core size")
        offset = 4 + ctx.tell() - start
        window = SourceWindow(ctx.parser().source())
        if size and not window.read(ctx.tell() + size - 1, 1):
            ctx.seek(start - 4)
            raise ctx.not_enough(size, 0, "CatBoost model core")
        node._value.update(core_offset=offset, core_size=size, part_ids=[], ctr_tables=[], regions=[])
        node._value["core"] = embed(node, "core", size, "schema")
        ctx._next_state(Parts)
        return pparse.AGAIN


class Parts(CatBoostState):
    """The core is loaded: read which parts follow it."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        core = plain(plain(node._value["core"])["root_table"])
        ids = [plain(item) for item in plain(core.get("ModelPartIds")) or []]
        node._value["part_ids"] = ids
        if ids[:1] != [CTR_PART]:
            ctx._next_state(Rest)
            return pparse.AGAIN
        start = ctx.tell()
        count = load_size(ctx, "CatBoost CTR table count")
        if count > MAX_CTR_TABLES:
            ctx.seek(start)
            raise pparse.UnsupportedFormatException(f"implausible CatBoost CTR table count {count}")
        node._value["ctr_count"] = count
        ctx._next_state(CtrTable)
        return pparse.AGAIN


class CtrTable(CatBoostState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        index = len(node._value["ctr_tables"])
        if index == node._value["ctr_count"]:
            ctx._next_state(Rest)
            return pparse.AGAIN
        start = ctx.tell()
        size = load_size(ctx, "CatBoost CTR table size")
        try:
            table = embed(node, f"ctr{index}", size, "ctr_schema")
        except pparse.EndOfDataException:
            ctx.seek(start)
            raise
        node._value["ctr_tables"].append(table)
        return pparse.AGAIN


class Rest(CatBoostState):
    """Text and embedding collections (and anything unexplained) stay opaque."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        position = ctx.tell()
        length = window.remaining(position)
        if length is None:
            raise ctx.not_enough(1, 0, "CatBoost model length")
        if length:
            later = [name for name in node._value["part_ids"] if name != CTR_PART]
            node._value["regions"].append(
                dict(
                    kind="opaque",
                    name=",".join(later) or "trailing bytes",
                    offset=position - window.start,
                    length=length,
                    evidence="model part without a decoded layout" if later else "bytes after the last listed part",
                )
            )
        ctx._next_state(Complete)
        return pparse.ASCEND
