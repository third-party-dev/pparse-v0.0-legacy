#!/usr/bin/env python3

# darknet/state.py

"""
Darknet ``.weights`` states (docs/formats/FORMAT-darknet.md). The payload has no structure of its own: the ``.cfg``
says which float32 tensors follow, so the layout is derived by ``meta.layer_spec`` one layer per step.

    Header -> Seen -> CfgSetup -> Layer (one layer per step, AGAIN) -> PayloadEnd        with a cfg
                           \\-> RawPayload                                                without one
    DarknetParsingTensor: an UNLOADED node per tensor, read on demand

Offsets in values are relative to the extraction start. Tensor nodes are never queued.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.darknet import meta
from thirdparty.pparse.lib.derive import source_window


class DarknetParsingState(pparse.State):
    """Base class of darknet weights parser states."""


class DarknetParsingComplete(DarknetParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


def _bad(message: str) -> pparse.UnsupportedFormatException:
    return pparse.UnsupportedFormatException(message)


def _final_size(ctx: pparse.NodeContext) -> Optional[int]:
    """Size of the extraction once it is final, else ``None`` (the length may still grow)."""
    return source_window(ctx.parser().source())[2]


class DarknetParsingTensor(DarknetParsingState):
    """A tensor (or the raw payload): reads its float32 bytes when loaded."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # read_exact, not read(left()): a Range does not check its length against the data.
        node._value = ctx.read_exact(ctx.left(), "darknet tensor")
        ctx._next_state(DarknetParsingComplete)
        return pparse.ASCEND


class DarknetParsingHeader(DarknetParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        major, minor, revision = ctx.peek_unpack("<iii", "darknet header")
        if min(major, minor, revision) < 0 or max(major, minor, revision) > 1 << 20:
            raise _bad(f"implausible darknet header version {major}.{minor}.{revision}")
        seen_size, transpose, conflict = meta.header_layout(major, minor)
        ctx.skip(meta.HEADER_BYTES)
        node._value["header"] = dict(
            major=major, minor=minor, revision=revision, seen_size=seen_size, transpose=transpose,
            seen_rule_conflict=conflict, seen=None,
        )  # fmt: skip
        ctx._next_state(DarknetParsingSeen)
        return pparse.AGAIN


class DarknetParsingSeen(DarknetParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        header = node._value["header"]
        raw = ctx.peek_exact(header["seen_size"], "darknet seen counter")
        header["seen"] = struct.unpack("<Q" if header["seen_size"] == 8 else "<I", raw)[0]
        ctx.skip(header["seen_size"])
        node._value["data_start"] = ctx.tell() - source_window(ctx.parser().source())[1]
        ctx._next_state(DarknetParsingCfgSetup)
        return pparse.AGAIN


class DarknetParsingCfgSetup(DarknetParsingState):
    """Find the cfg (D2: group member, option, sibling), queue its parse as required, or go header-only."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()
        from thirdparty.pparse.lazy.darknet.cfg import configure_pparser as cfg_factory

        root = node._value
        root.update(cfg=None, cfg_source=None, layers=[], next_offset=root["data_start"], floats=0)
        members = parser.members()
        path = parser.options().get("cfg")
        if "cfg" in members:
            cfg_parser = cfg_factory()(members["cfg"], "darknet_cfg")
            root["cfg_source"] = "member"
        elif path:
            cfg_parser = cfg_factory().from_fpath(str(path), parent=node)
            root["cfg_source"] = "option"
        else:
            sibling = self._sibling(ctx) if parser.options().get("find_cfg", True) else None
            cfg_parser = cfg_factory().from_fpath(sibling, parent=node) if sibling else None
            root["cfg_source"] = "sibling" if sibling else None
        if cfg_parser is None:
            ctx._next_state(DarknetParsingRawPayload)
            return pparse.AGAIN
        root["cfg"] = cfg_parser.new_result_root(parent=node)
        ctx.queue(root["cfg"], required=True)  # the next state reads it
        ctx._next_state(DarknetParsingLayer)
        return pparse.AGAIN

    @staticmethod
    def _sibling(ctx: pparse.NodeContext) -> Optional[str]:
        """``<stem>.cfg`` beside a weights file that is a whole file on disk (not a slice or a member)."""
        data, start, size = source_window(ctx.parser().source())
        path = data.path() if hasattr(data, "path") else None
        if not path or start != 0 or size != getattr(data, "length", None):
            return None
        candidate = Path(path).with_suffix(".cfg")
        return str(candidate) if candidate.is_file() else None


class DarknetParsingLayer(DarknetParsingState):
    """One layer per step: shapes, tensors and their UNLOADED nodes."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        sections: List[Any] = root["cfg"].value["sections"]
        layers: List[Dict[str, Any]] = root["layers"]
        index = len(layers)
        if index >= len(sections) - 1:
            ctx._next_state(DarknetParsingPayloadEnd)
            return pparse.AGAIN
        net = sections[0].value
        net_options = net["options"]
        shape = meta.net_shape(net_options)
        outs = [tuple(layer["out"]) for layer in layers]
        section = sections[index + 1].value
        try:
            spec = meta.layer_spec(
                index, section["type"], section["options"], outs, shape,
                root["header"]["transpose"], meta.opt_int(net_options, "inputs", shape[0] * shape[1] * shape[2]),
            )  # fmt: skip
        except pparse.UnsupportedFormatException as error:
            root["unsupported"] = dict(
                layer=index, type=section["type"], error=str(error), offset=root["next_offset"], length=None
            )
            raise
        data, base, _size = source_window(ctx.parser().source())
        offset = root["next_offset"]
        tensors: Dict[str, Any] = {}
        shapes: Dict[str, List[int]] = {}
        for tensor in spec.tensors:
            reader = data.open(base + offset)  # not a Range seek: that clamps to the end of a truncated file
            tensors[tensor.name] = ctx.parser().new_node(
                node, reader=reader, length=4 * tensor.count, state=DarknetParsingTensor
            )
            shapes[tensor.name] = list(tensor.shape)
            offset += 4 * tensor.count
        layers.append(
            dict(
                index=index, type=spec.type, out=list(spec.out_shape), inputs=list(spec.inputs),
                offset=root["next_offset"], nbytes=offset - root["next_offset"], tensors=tensors, shapes=shapes,
                notes=list(spec.notes), **{"in": list(spec.in_shape)},
            )
        )  # fmt: skip
        root["floats"] += spec.floats
        root["next_offset"] = offset
        return pparse.AGAIN


class DarknetParsingPayloadEnd(DarknetParsingState):
    """The layout is complete: the file must hold ``expected_bytes``; more is recorded as trailing."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        expected = root["next_offset"]
        root["expected_bytes"] = expected
        base = source_window(ctx.parser().source())[1]
        if expected > root["data_start"]:
            last = ctx.reader()
            last.seek(base + expected - 1)
            if len(last.peek(1)) < 1:
                raise ctx.not_enough(expected, max(0, last.tell() - base), "darknet payload")
        size = _final_size(ctx)
        if size is None:
            raise ctx.not_enough(expected + 1, expected, "darknet payload end (size not final)")
        root["trailing_bytes"] = max(0, size - expected)
        ctx._next_state(DarknetParsingComplete)
        return pparse.ASCEND


class DarknetParsingRawPayload(DarknetParsingState):
    """No cfg: the payload is one UNLOADED node and a float count."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        size = _final_size(ctx)
        if size is None:
            raise ctx.not_enough(root["data_start"] + 1, root["data_start"], "darknet payload (size not final)")
        left = size - root["data_start"]
        root.update(float_count=left // 4, misaligned_bytes=left % 4, expected_bytes=None, trailing_bytes=0)
        reader = ctx.reader()
        root["payload"] = ctx.parser().new_node(node, reader=reader, length=left, state=DarknetParsingTensor)
        ctx._next_state(DarknetParsingComplete)
        return pparse.ASCEND
