"""States of the Keras parser: pick the carrier, then queue the parsers that read it."""

from __future__ import annotations

import logging
from typing import Any, Dict

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.keras import meta
from thirdparty.pparse.lib.derive import source_window

log = logging.getLogger(__name__)


class KerasParsingState(pparse.State):
    """Base class of Keras parser states."""


class KerasParsingComplete(KerasParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


class KerasParsingStart(KerasParsingState):
    """Choose the carrier from the first bytes and queue its parser as a required child."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        head = ctx.peek_at_least(4, 8, "Keras signature")
        if head.startswith(meta.HDF5_SIGNATURE):
            from thirdparty.pparse.lazy.hdf5 import configure_pparser

            node._value["kind"] = "hdf5"
            parser = configure_pparser().from_reader(ctx.reader(), parent=node)
            node._value["hdf5"] = parser.new_result_root(parent=node)
            ctx.queue(node._value["hdf5"], required=True)
            ctx._next_state(KerasParsingComplete)
            return pparse.AGAIN
        if head.startswith(meta.ZIP_SIGNATURE):
            from thirdparty.pparse.lazy.zip import configure_pparser

            node._value["kind"] = "zip"
            parser = configure_pparser().from_reader(ctx.reader(), parent=node)
            node._value["zip"] = parser.new_result_root(parent=node)
            ctx.queue(node._value["zip"], required=True)
            ctx._next_state(KerasParsingMembers)
            return pparse.AGAIN
        if head.lstrip()[:1] == b"{":
            node._value["kind"] = "index"
            ctx._next_state(KerasParsingIndex)
            return pparse.AGAIN
        raise pparse.UnsupportedFormatException(f"not a Keras file: starts with {head[:8]!r}")


class KerasParsingMembers(KerasParsingState):
    """The zip is loaded: record the Keras members and queue the weights HDF5 member."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        zip_root = node._value["zip"]
        zip_parser = zip_root.ctx().parser()
        members: Dict[str, Dict[str, Any]] = {}
        for entry in zip_root.value:
            info = entry.value
            name = info.get("fname")
            if isinstance(name, str) and name not in members:
                members[name] = {
                    "name": name,
                    "child": info.get("data_child"),
                    "compression": info.get("compression"),
                    "size": info.get("uncomp_size", info.get("comp_len")),
                }
        node._value["members"] = members
        weights = members.get(meta.WEIGHTS_MEMBER)
        if weights is not None and weights["child"] is not None:
            from thirdparty.pparse.lazy.hdf5 import configure_pparser

            child = zip_parser.source().children()[weights["child"]]
            node._value["hdf5"] = configure_pparser()(child).new_result_root(parent=node)
            ctx.queue(node._value["hdf5"], required=True)
        else:
            node._value["hdf5"] = None
        ctx._next_state(KerasParsingComplete)
        return pparse.AGAIN


class KerasParsingIndex(KerasParsingState):
    """A ``.weights.json`` shard index: the bounded JSON parser reads it; the view interprets it."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        source = ctx.parser().source()
        _, _, size = source_window(source)
        if size is None:
            raise pparse.EndOfDataException("Keras shard index extent is pending")
        if size > meta.MAX_JSON:
            raise pparse.UnsupportedFormatException("Keras shard index exceeds the byte limit")
        parser = pparse.default_registry().parser("thirdparty.pparse.lazy.json")()(source, "keras_json")
        node._value["json"] = parser.new_result_root(parent=node)
        ctx.queue(node._value["json"], required=True)
        ctx._next_state(KerasParsingComplete)
        return pparse.AGAIN
