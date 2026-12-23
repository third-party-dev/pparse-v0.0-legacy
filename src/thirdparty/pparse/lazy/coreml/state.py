"""Core ML states: delegate protobuf and JSON; walk the MIL blob storage one blob per step."""

from __future__ import annotations

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.json import configure_pparser as json_parser
from thirdparty.pparse.lazy.protobuf import configure_pparser as protobuf_parser
from thirdparty.pparse.lib.derive import SourceWindow

SENTINEL = struct.pack("<I", 0xDEADBEEF)
ALIGNMENT = 64
MAX_BLOBS = 1 << 20
MODEL_TYPE = ".CoreML.Specification.Model"


class CoreMlState(pparse.State):
    """Base class of Core ML parser states."""


class Complete(CoreMlState, pparse.CompleteState):
    """Terminal state."""


class Start(CoreMlState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        kind = ctx.parser().forced_kind
        if kind is None:
            head = bytes(ctx.peek_at_least(1, 72, "Core ML file"))
            if head.lstrip()[:1] == b"{":
                kind = "manifest"
            elif head.startswith(b"program("):
                kind = "mil"
            elif head[:1] == b"\x08":
                kind = "model"
            else:
                head = bytes(ctx.peek_exact(68, "Core ML blob storage"))
                kind = "weights"
        node._value.update(kind=kind, regions=[])
        ctx._next_state({"model": Model, "weights": StorageHeader, "manifest": Manifest, "mil": Mil}[kind])
        return pparse.AGAIN


class Model(CoreMlState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        if bytes(ctx.peek_exact(1, "Core ML model")) != b"\x08":
            raise pparse.UnsupportedFormatException("a Core ML model starts with specificationVersion")
        parser = protobuf_parser(
            init_msgtype=MODEL_TYPE, pkg_namespace="thirdparty.pparse.data", relative_path="proto/coreml.pb",
            strict_bounds=False,
        )
        document = parser(ctx.parser().source()).new_result_root(parent=node)
        node._value["model"] = document
        ctx.queue(document, required=True)
        ctx._next_state(Complete)
        return pparse.ASCEND


class Manifest(CoreMlState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        document = json_parser()(ctx.parser().source()).new_result_root(parent=node)
        node._value["json"] = document
        ctx.queue(document, required=True)
        ctx._next_state(Complete)
        return pparse.ASCEND


class Mil(CoreMlState):
    def parse_data(self, node: pparse.Node) -> object:
        node._value["regions"].append(
            dict(kind="opaque", name="MIL program text", offset=0, length=None, evidence="starts with program(")
        )
        node.ctx()._next_state(Complete)
        return pparse.ASCEND


class StorageHeader(CoreMlState):
    """``storage_header``: u32 count, u32 version, 56 reserved bytes."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        count, version = struct.unpack_from("<II", bytes(ctx.peek_exact(ALIGNMENT, "Core ML storage header")))
        if version != 2 or not 0 <= count <= MAX_BLOBS:
            raise pparse.UnsupportedFormatException(f"unsupported MIL blob storage: version {version}, count {count}")
        ctx.skip(ALIGNMENT)
        node._value.update(count=count, version=version, blobs=[])
        ctx._next_state(Blob)
        return pparse.AGAIN


class Blob(CoreMlState):
    """``blob_metadata`` (64 bytes), then the data; the next entry is 64-byte aligned."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        value = node._value
        window = SourceWindow(ctx.parser().source())
        if len(value["blobs"]) == value["count"]:
            ctx._next_state(Complete)
            return pparse.ASCEND
        position = ctx.tell() - window.start
        aligned = (position + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        header = window.read(window.start + aligned, ALIGNMENT)
        if len(header) < ALIGNMENT:
            raise ctx.not_enough(ALIGNMENT, len(header), "Core ML blob metadata")
        sentinel, dtype, size, offset, padding_bits = struct.unpack_from("<4sIQQQ", header)
        if sentinel != SENTINEL:
            raise pparse.UnsupportedFormatException(f"Core ML blob metadata at {aligned} has no sentinel")
        if offset < aligned + ALIGNMENT or size >= 1 << 48 or offset >= 1 << 48:
            raise pparse.UnsupportedFormatException("impossible Core ML blob extent")
        if size and not window.read(window.start + offset + size - 1, 1):
            raise ctx.not_enough(size, 0, "Core ML blob data")
        if aligned > position:
            value["regions"].append(
                dict(kind="padding", name="blob alignment", offset=position, length=aligned - position, evidence="64 bytes")
            )
        data = ctx.parser().new_node(node, reader=window.data.open(window.start + offset), length=size, state=BlobData)
        value["blobs"].append(
            dict(metadata_offset=aligned, dtype=dtype, size=size, offset=offset, padding_bits=padding_bits, data=data)
        )
        ctx.seek(window.start + offset + size)
        return pparse.AGAIN


class BlobData(CoreMlState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        node._value = ctx.read_exact(ctx.left(), "Core ML blob")
        ctx._next_state(Complete)
        return pparse.ASCEND
