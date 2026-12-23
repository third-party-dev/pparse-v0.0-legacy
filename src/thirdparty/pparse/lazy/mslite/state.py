"""Tells the four kinds of MindSpore Lite file apart and hands the model to the flatbuffers parser."""

from __future__ import annotations

import struct
from typing import Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import configure_pparser as configure_flatbuffers
from thirdparty.pparse.lib.derive import SourceWindow

SCHEMAS = {name: f"fbs/mslite/{name.lower()}.json" for name in ("MSL0", "MSL1", "MSL2")}
# decrypt.cc MAGIC_NUM: starts every AES-GCM chunk of an encrypted model.
ENCRYPTED_MAGIC = 0x7F3A5ED8
TAG_SIZE = 16
CHUNK_HEADER = 4 + TAG_SIZE + 4  # magic, GCM tag, block size; the block is iv_len, iv, cipher_len, cipher
MAX_IV = 1024
# meta_graph_serializer.cc: magic of the .msw weight file and the size of its zero-filled head.
WEIGHTS_MAGIC = 0x12345678
WEIGHTS_HEAD = 4096


def identify(head: bytes) -> Optional[str]:
    """The kind an 8-byte head announces; ``None`` for MSL0, which has no signature."""
    if head[4:8] in (b"MSL1", b"MSL2"):
        return head[4:8].decode()
    if len(head) >= 4:
        magic = struct.unpack_from("<I", head)[0]
        if magic == ENCRYPTED_MAGIC:
            return "encrypted"
        if magic == WEIGHTS_MAGIC:
            return "msw"
    return None


def _chunk(data: bytes) -> Optional[dict]:
    """Decode a chunk header from ``data`` (24 bytes, then the block's iv part). Raises when it is contradictory."""
    magic, tag, block, iv_len = struct.unpack_from("<I16sii", data)
    if magic != ENCRYPTED_MAGIC or iv_len <= 0 or iv_len > MAX_IV or block <= iv_len + 8:
        raise pparse.UnsupportedFormatException("not a MindSpore Lite encryption chunk")
    if len(data) < CHUNK_HEADER + 8 + iv_len:
        return None
    cipher = struct.unpack_from("<i", data, CHUNK_HEADER + 4 + iv_len)[0]
    if cipher != block - iv_len - 8:
        raise pparse.UnsupportedFormatException("encryption chunk lengths disagree")
    start = CHUNK_HEADER + 4
    return dict(tag=tag.hex(), iv=data[start : start + iv_len].hex(), cipher_offset=start + iv_len + 4, cipher_length=cipher)


def encrypted_framing(head: bytes) -> bool:
    try:
        return len(head) >= CHUNK_HEADER + 4 and _chunk(head[: CHUNK_HEADER + 8 + MAX_IV]) is not None
    except pparse.UnsupportedFormatException:
        return False


class MsliteState(pparse.State):
    """Base class of MindSpore Lite parser states."""


class Complete(MsliteState, pparse.CompleteState):
    """Terminal state."""


class Header(MsliteState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        head = bytes(ctx.peek_exact(8, "MindSpore Lite header"))
        kind = identify(head)
        if kind == "encrypted":
            node._value.update(format=kind, chunks=[], regions=[])
            ctx._next_state(EncryptedChunk)
            return pparse.AGAIN
        if kind == "msw":
            node._value.update(format=kind, regions=[])
            ctx._next_state(Weights)
            return pparse.AGAIN
        source = ctx.parser().source()
        # The child has the reader of the file itself, so a model that is still arriving can be resumed.
        child = pparse.BytesExtraction.child_of(source, f"{source.name()}/model", source.open())
        model = configure_flatbuffers(pkg_namespace="thirdparty.pparse.data", relative_path=SCHEMAS[kind or "MSL0"])(child, "flatbuffers")
        node._value.update(format=kind or "MSL0", model=model.new_result_root(parent=node))
        ctx.queue(node._value["model"])
        ctx._next_state(Complete)
        return pparse.ASCEND


class EncryptedChunk(MsliteState):
    """One AES-GCM chunk per step. The key is not in the file: the cipher text stays an encrypted region."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        if node._value["chunks"] and window.ends_at(ctx.tell()):
            ctx._next_state(Complete)
            return pparse.ASCEND
        iv_len = struct.unpack_from("<i", ctx.peek_exact(CHUNK_HEADER + 4, "encryption chunk header"), CHUNK_HEADER)[0]
        chunk = _chunk(bytes(ctx.peek_exact(CHUNK_HEADER + 8 + min(max(iv_len, 0), MAX_IV), "encryption chunk iv")))
        size = chunk["cipher_offset"] + chunk["cipher_length"]
        available = window.remaining(ctx.tell())
        if available is not None and available < size:
            raise ctx.not_enough(size, available, "encryption chunk")
        offset = ctx.tell() - window.start
        chunk["offset"] = offset
        chunk["cipher_offset"] += offset
        node._value["chunks"].append(chunk)
        node._value["regions"].append(
            dict(
                kind="encrypted", name=f"chunk[{len(node._value['chunks']) - 1}]", offset=chunk["cipher_offset"],
                length=chunk["cipher_length"], evidence="AES-GCM with a key that is not in the file",
            )
        )
        ctx.skip(size)
        return pparse.AGAIN


class Weights(MsliteState):
    """``.msw``: a 4096-byte head, then tensor bytes that only the ``.ms`` can tell apart."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        head = ctx.peek_exact(WEIGHTS_HEAD, "MindSpore Lite weight file head")
        if any(head[4:]):
            raise pparse.UnsupportedFormatException("the head of a MindSpore Lite weight file is zero after its magic")
        node._value["regions"] = [
            dict(kind="padding", name="head", offset=4, length=WEIGHTS_HEAD - 4, fill=0, evidence="E5"),
            dict(kind="opaque", name="tensor data", offset=WEIGHTS_HEAD, length=None, evidence="located by Tensor.externalData in the .ms"),
        ]
        ctx._next_state(Complete)
        return pparse.ASCEND
