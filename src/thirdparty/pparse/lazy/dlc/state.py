"""ZIP handoff, or one ``model`` / ``model.params`` member."""

from __future__ import annotations

from typing import Any, Dict, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers.embed import embed
from thirdparty.pparse.lib.derive import SourceWindow

SCHEMA = "fbs/dlc/schema.json"
HEADER_MAGIC = b"\xd5\x0a"
IDENTIFIERS = (b"NETD", b"NETP", b"NR64")
MEMBERS = ("model", "model.params")
# (identifier, major) -> root table of the reverse-engineered schema (Netron tools/dlc.fbs).
ROOTS = {
    (b"NETD", 3): "dlc.v3.Model", (b"NETD", 4): "dlc.v4.Model",
    (b"NETP", 3): "dlc.v3.ModelParameters", (b"NETP", 4): "dlc.v4.ModelParameters",
    (b"NR64", 4): "dlc.v4.ModelParameters64",
}


class DlcState(pparse.State):
    """Base class of DLC parser states."""


class Complete(DlcState, pparse.CompleteState):
    """Terminal state."""


def signature(head: bytes) -> Optional[Dict[str, Any]]:
    """``{header, major, minor, identifier}`` of a member, or ``None``. Netron ``_signature`` rules."""
    header, major, minor = 0, 3, 0
    if head[:2] == HEADER_MAGIC and len(head) >= 8 and not (head[3] or head[5] or head[6]):
        header, major, minor = 8, head[2], head[4]
    identifier = head[header + 4 : header + 8]
    if identifier not in IDENTIFIERS:
        identifier = b""
    if not header and not identifier:
        return None
    return dict(header=header, major=major, minor=minor, identifier=identifier.decode())


class Start(DlcState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        head = bytes(ctx.peek_at_least(4, 16, "DLC signature"))
        if head.startswith(b"PK\x03\x04"):
            from thirdparty.pparse.lazy.zip import configure_pparser as zip_parser

            node._value["kind"] = "archive"
            node._value["zip"] = zip_parser().from_reader(ctx.reader(), parent=node).new_result_root(parent=node)
            ctx.queue(node._value["zip"], required=True)
            ctx._next_state(Members)
            return pparse.AGAIN
        found = signature(head)
        if found is None:
            if len(head) < 16:
                raise ctx.not_enough(16, len(head), "DLC signature")
            raise pparse.UnsupportedFormatException("not a DLC archive or member")
        node._value.update(kind="member", tables=None, **found)
        ctx._next_state(Member)
        return pparse.AGAIN


class Members(DlcState):
    """The zip is loaded: parse ``model`` and ``model.params`` over their member extractions."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        zip_root = node._value["zip"]
        parser = zip_root.ctx().parser()
        members: Dict[str, Dict[str, Any]] = {}
        for entry in zip_root.value:
            info = entry.value
            name = info.get("fname")
            if isinstance(name, str) and name not in members:
                members[name] = dict(name=name, child=info.get("data_child"), size=info.get("uncomp_size", info.get("comp_len")))
        if not any(name in members for name in MEMBERS):
            raise pparse.UnsupportedFormatException("zip without a DLC model or model.params member")
        node._value.update(members=members, parts={})
        for name in MEMBERS:
            member = members.get(name)
            if member is None or member["child"] is None:
                continue
            child = parser.source().children()[member["child"]]
            part = type(ctx.parser())(child).new_result_root(parent=node)
            ctx.queue(part, required=True)
            node._value["parts"][name] = part
        ctx._next_state(Complete)
        return pparse.ASCEND


class Member(DlcState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        length = window.remaining(ctx.tell())
        if length is None:
            raise ctx.not_enough(1, 0, "DLC member length")
        value = node._value
        root = ROOTS.get((value["identifier"].encode(), value["major"]))
        if root is None:
            value["regions"].append(
                dict(
                    kind="opaque", name=f"DLC v{value['major']} data", offset=0, length=None,
                    evidence="no schema for this major version (v2 is undocumented)",
                )
            )
            ctx._next_state(Complete)
            return pparse.ASCEND
        start = ctx.tell()
        ctx.skip(value["header"])
        try:
            value["tables"] = embed(node, "tables", length - value["header"], SCHEMA, "DLC member", root=root)
        except pparse.EndOfDataException:
            ctx.seek(start)
            raise
        ctx._next_state(Nested if value["identifier"] == "NR64" else Complete)
        return pparse.AGAIN if value["identifier"] == "NR64" else pparse.ASCEND


class Nested(DlcState):
    """``ModelParameters64.params`` holds a second FlatBuffers buffer (``NETP``)."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        tables = node._value["tables"]
        table = tables.value["root_table"]
        while isinstance(table, pparse.Node):
            table = table.value
        blob = table.get("params")
        if isinstance(blob, pparse.Node):
            position = blob.tell() + 4
            window = SourceWindow(tables.ctx().parser().source())
            length = int.from_bytes(window.read(position - 4, 4), "little")
            # The nested buffer has no member header: its root is the v4 table.
            ctx.seek(position)
            node._value["params"] = embed(
                node, "params", length, SCHEMA, "DLC nested parameters", root="dlc.v4.ModelParameters"
            )
        ctx._next_state(Complete)
        return pparse.ASCEND
