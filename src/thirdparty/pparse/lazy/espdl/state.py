"""``EDLn`` header + FlatBuffers ``espdl.Model``, or a ``PDLn`` table of such images."""

from __future__ import annotations

from typing import Any

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers.embed import embed
from thirdparty.pparse.lib.derive import SourceWindow

SCHEMA = "fbs/espdl/schema.json"
# Header sizes (fbs_loader.cpp create_fbs_model).
MODEL_HEADER = {b"EDL1": 12, b"EDL2": 16}
PACKAGES = (b"PDL1", b"PDL2", b"PDL3")
MAGICS = tuple(MODEL_HEADER) + PACKAGES
ENTRY_SIZE = 12
MAX_MODELS = 4096
MAX_NAME = 1024


class EspdlState(pparse.State):
    """Base class of ESP-DL parser states."""


class Complete(EspdlState, pparse.CompleteState):
    """Terminal state."""


def _need(ctx: Any, offset: int, length: int, what: str) -> bytes:
    """``length`` bytes at file offset ``offset``, without moving."""
    window = SourceWindow(ctx.parser().source())
    data = window.read(window.start + offset, length)
    if len(data) < length:
        raise ctx.not_enough(length, len(data), what)
    return data


def _offset(ctx: Any) -> int:
    return ctx.tell() - SourceWindow(ctx.parser().source()).start


def read_image(node: pparse.Node, entry: dict) -> None:
    """One ``EDLn`` image at the current position: header, then the model unless it is encrypted."""
    ctx = node.ctx()
    offset = _offset(ctx)
    magic = _need(ctx, offset, 4, "ESP-DL magic")
    size = MODEL_HEADER.get(magic)
    if size is None:
        raise pparse.UnsupportedFormatException(f"no ESP-DL model at offset {offset}: {magic!r}")
    header = _need(ctx, offset, size, "ESP-DL model header")
    mode = int.from_bytes(header[4:8], "little")
    length = int.from_bytes(header[8:12], "little")
    if mode > 1:
        raise pparse.UnsupportedFormatException(f"unknown ESP-DL encryption mode {mode}")
    if length:
        _need(ctx, offset + size + length - 1, 1, "ESP-DL model data")
    entry.update(format=magic.decode(), offset=offset, encrypted=bool(mode), data_offset=offset + size, data_length=length)
    start = ctx.tell()
    ctx.skip(size)
    try:
        if mode:
            ctx.skip(length)
            entry["model"] = None
            node._value["regions"].append(
                dict(
                    kind="encrypted", name=entry["name"] or "model", offset=offset + size, length=length,
                    evidence="header flag 1: AES-128-CTR with a key that is not in the file",
                )
            )
        else:
            index = len(node._value["models"])
            entry["model"] = embed(node, f"model{index}", length, SCHEMA, "ESP-DL model")
    except pparse.EndOfDataException:
        ctx.seek(start)
        raise
    node._value["models"].append(entry)


class Header(EspdlState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        magic = bytes(ctx.peek_exact(4, "ESP-DL magic"))
        if magic in MODEL_HEADER:
            node._value.update(format=magic.decode(), models=[], regions=[])
            ctx._next_state(Single)
            return pparse.AGAIN
        if magic not in PACKAGES:
            raise pparse.UnsupportedFormatException("not an ESP-DL model (no EDL/PDL magic)")
        found = dict(format=magic.decode(), models=[], regions=[])
        if magic == b"PDL3":
            header = bytes(ctx.peek_exact(60, "ESP-DL package header"))
            found.update(
                package_version=header[4:20].split(b"\0")[0].decode("ascii", "replace"),
                package_size=int.from_bytes(header[20:24], "little"),
                sha256=header[24:56].hex(),
            )
            count, table = int.from_bytes(header[56:60], "little"), 60
        else:
            count, table = int.from_bytes(ctx.peek_exact(8, "ESP-DL package header")[4:], "little"), 8
        if not 0 < count <= MAX_MODELS:
            raise pparse.UnsupportedFormatException(f"implausible ESP-DL model count {count}")
        data = bytes(ctx.peek_exact(table + count * ENTRY_SIZE, "ESP-DL package table"))[table:]
        entries = []
        for index in range(count):
            offset, name_offset, name_length = (
                int.from_bytes(data[index * ENTRY_SIZE + at : index * ENTRY_SIZE + at + 4], "little") for at in (0, 4, 8)
            )
            if name_length > MAX_NAME or offset < table + count * ENTRY_SIZE:
                raise pparse.UnsupportedFormatException(f"ESP-DL package entry {index} is out of range")
            name = _need(ctx, name_offset, name_length, "ESP-DL model name").decode("utf-8", "replace")
            entries.append((offset, name))
        node._value.update(found, entries=[list(entry) for entry in entries])
        ctx._next_state(PackageModel)
        return pparse.AGAIN


class PackageModel(EspdlState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        index = len(node._value["models"])
        if index == len(node._value["entries"]):
            node._value.pop("entries")
            ctx._next_state(Complete)
            return pparse.ASCEND
        offset, name = node._value["entries"][index]
        window = SourceWindow(ctx.parser().source())
        _need(ctx, offset, 4, "ESP-DL packaged model")
        ctx.seek(window.start + offset)
        read_image(node, dict(name=name))
        return pparse.AGAIN


class Single(EspdlState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        read_image(node, dict(name=None))
        window = SourceWindow(ctx.parser().source())
        if window.remaining(ctx.tell()):
            node._value["regions"].append(
                dict(kind="trailing", name="after the model", offset=_offset(ctx), length=None, evidence="beyond data_length")
            )
        ctx._next_state(Complete)
        return pparse.ASCEND
