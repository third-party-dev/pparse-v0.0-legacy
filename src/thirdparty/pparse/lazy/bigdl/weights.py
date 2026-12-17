"""BigDL companion weight storage, written by Java DataOutputStream."""

from __future__ import annotations

import struct
from typing import Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.bigdl.weights"
MAGIC = struct.pack(">i", 3721)
DIGEST_SIZE = 16
# Companion IDs are Scala BigDLDataType enumeration ordinals.
TYPES = {
    0: ("F32", 4),
    1: ("F64", 8),
    2: ("U16", 2),
    3: ("BOOL", 1),
    4: ("STRING", None),
    5: ("I32", 4),
    6: ("I16", 2),
    7: ("I64", 8),
    8: ("BYTES", None),
    9: ("I8", 1),
}


class WeightContext(pparse.NodeContext):
    XML_FIELDS = ("payload_length",)
    payload_length = None


class WeightsState(pparse.State):
    """Base state for the companion parser."""


class Complete(WeightsState, pparse.CompleteState):
    pass


class Payload(WeightsState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        length = ctx.payload_length if ctx.payload_length is not None else ctx.left()
        node._value = ctx.read_exact(length, "BigDL weight payload")
        ctx.finish(node, advance_parent=False)
        ctx._next_state(Complete)
        return pparse.ASCEND


class Header(WeightsState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        magic, count = ctx.peek_unpack(">4si", "BigDL weight header")
        if magic != MAGIC or count < 0:
            raise pparse.UnsupportedFormatException("Invalid BigDL weight signature or record count")
        ctx.skip(8)
        node._value.update(count=count, storages={})
        ctx._next_state(Record)
        return pparse.AGAIN


class Record(WeightsState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        storages = node._value["storages"]
        if len(storages) == node._value["count"]:
            ctx._next_state(Digest)
            return pparse.AGAIN

        storage_id, dtype_id, count = ctx.peek_unpack(">iii", "BigDL weight record")
        if storage_id in storages or dtype_id not in TYPES or count < 0:
            raise pparse.UnsupportedFormatException("Invalid BigDL weight storage ID, dtype or element count")
        dtype, width = TYPES[dtype_id]
        _, start, _ = source_window(ctx.parser().source())
        offset = ctx.tell() + 12 - start
        ctx.skip(12)
        node._value["record"] = {"id": storage_id, "type": dtype, "count": count, "offset": offset}
        if width is None:
            node._value["record"]["remaining"] = count
            ctx._next_state(VariableElement)
        else:
            node._value["record"]["nbytes"] = width * count
            ctx._next_state(FixedPayload)
        return pparse.AGAIN


class FixedPayload(WeightsState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        record = node._value["record"]
        length = record["nbytes"]
        if length > ctx.left():
            raise ctx.not_enough(length, ctx.left(), "BigDL weight storage")
        record["data"] = ctx.parser().new_node(node, length=length, state=Payload, payload_length=length)
        ctx.skip(length)
        node._value["storages"][record["id"]] = node._value.pop("record")
        ctx._next_state(Record)
        return pparse.AGAIN


class VariableElement(WeightsState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        record = node._value["record"]
        if record["remaining"]:
            (length,) = ctx.peek_unpack(">i", "BigDL weight element length")
            if length < 0:
                raise pparse.UnsupportedFormatException("Negative BigDL weight element length")
            if 4 + length > ctx.left():
                raise ctx.not_enough(4 + length, ctx.left(), "BigDL variable weight element")
            ctx.skip(4 + length)
            record["remaining"] -= 1
            return pparse.AGAIN

        _, start, _ = source_window(ctx.parser().source())
        length = ctx.tell() - start - record["offset"]
        reader = ctx.reader()
        reader.seek(start + record["offset"])
        record["nbytes"] = length
        record["data"] = ctx.parser().new_node(node, reader=reader, length=length, state=Payload, payload_length=length)
        del record["remaining"]
        node._value["storages"][record["id"]] = node._value.pop("record")
        ctx._next_state(Record)
        return pparse.AGAIN


class Digest(WeightsState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        (size,) = ctx.peek_unpack(">i", "BigDL weight checksum length")
        if size != DIGEST_SIZE:
            raise pparse.UnsupportedFormatException("BigDL weight checksum must be 16 bytes")
        _, start, total = source_window(ctx.parser().source())
        node._value["digest_offset"] = ctx.tell() - start
        node._value["md5"] = ctx.read_exact(4 + size, "BigDL weight checksum")[4:]
        covered = ctx.tell() - start
        node._value["regions"] = []
        if total is not None and covered < total:
            node._value["regions"].append(
                {
                    "kind": "opaque",
                    "name": "trailing bytes",
                    "offset": covered,
                    "length": total - covered,
                    "evidence": "after the BigDL weight checksum",
                }
            )
        node._value["coverage"] = {"known": covered, "total": total}
        ctx._next_state(Complete)
        return pparse.ASCEND


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: object) -> type:
    class Parser(pparse.Parser):
        CONTEXT_CLASS = WeightContext

        def __init__(self, source: pparse.Extraction, id: str = "bigdl_weights") -> None:
            super().__init__(source, id, WeightsState)

        def make_root_node(self, parent: Optional[pparse.Node] = None, init_state: type = Header) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=init_state)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return cursor.peek(4) == MAGIC

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    if not sample.head.startswith(MAGIC):
        return None
    if len(sample.head) >= 8:
        count = struct.unpack_from(">i", sample.head, 4)[0]
        if count < 0:
            return None
        tail = sample.tail or sample.head
        if (
            sample.size is not None
            and 28 + count * 12 <= sample.size
            and (sample.tail or len(sample.head) == sample.size)
            and tail[-20:-16] == b"\0\0\0\x10"
        ):
            return Match(Rank.STRUCTURE, "BigDL weight signature and MD5 trailer", "BigDL weights")
    return Match(Rank.MAGIC, "BigDL weight signature", "BigDL weights")


INFO = ParserInfo(MODULE, probe=probe, label="BigDL weights", default_load=LoadPolicy("full"), partial_ok=True)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(WeightsState)
    registry.register_type(WeightContext)
