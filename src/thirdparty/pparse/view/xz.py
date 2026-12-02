"""View of xz / lzma files: streams, blocks (from the front walk), per-block decode/verify, recovery."""

from __future__ import annotations

import logging
import struct
import zlib
from typing import Any, Dict, Iterator, List, Tuple, Union

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.xz import meta
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View

log = logging.getLogger(__name__)


class Block:
    """One xz block: decode it alone (liblzma verifies its header CRC and its check)."""


    def __init__(self, view: Xz, stream: Dict[str, Any], entry: Dict[str, Any]) -> None:
        self._view, self._stream, self.entry = view, stream, entry


    def _filters(self) -> list:
        return meta.filter_chain(self.entry["filters"])


    def decode(self) -> bytes:
        """The block's output; ``UnsupportedFormatException`` if corrupt or its filters are unsupported."""
        e = self.entry
        if e["status"] != "complete" or e["span"] is None:
            raise pparse.UnsupportedFormatException(f"xz block {e['index']} is {e['status']}")
        self._filters()  # raises for a filter this Python's lzma lacks
        data, _start, _size = source_window(self._view._extraction)
        flags = self._stream["flags"]
        header = meta.MAGIC + flags + struct.pack("<I", zlib.crc32(flags) & 0xFFFFFFFF)
        raw = bytes(data.open(e["offset"]).peek(e["span"]))
        if len(raw) < e["span"]:
            raise pparse.EndOfDataException(f"xz block {e['index']} is cut short")
        return meta.decode_block(header, raw)


    def verify(self) -> bool:
        """Whether the block decodes and its check matches."""
        try:
            ok = len(self.decode()) == self.entry["uncomp_size"]
        except pparse.UnsupportedFormatException:
            ok = False
        self.entry["check"]["ok"] = ok
        return ok


class Xz(View):
    """xz and legacy lzma files."""

    PARSER_MODULE = "thirdparty.pparse.lazy.xz"
    RESULT_KEY = "xz"
    DEFAULT_NAME = "unnamed.xz"


    def layout_source(self) -> str:
        return self.root_node().value["layout_source"]


    def streams(self) -> List[Dict[str, Any]]:
        """Every stream's value, walking the chain (this walks all block headers; no decoding)."""
        out: List[Dict[str, Any]] = []
        for node in self.root_node().value["streams"][:1]:
            while node is not None:
                value = node.value
                out.append(value)
                try:
                    value["blocks"].load()
                except pparse.EndOfDataException as e:
                    self._record(e)
                    break
                node = value["next"]
        return out


    def blocks(self) -> List[Block]:
        return [Block(self, s, e) for s in self.streams() for e in s["blocks"].value]


    def block(self, i: int) -> Block:
        return self.blocks()[i]


    def payload(self) -> pparse.Reader:
        """A ``Reader`` over the decoded payload (an open-ended range)."""
        name = self.root_node().value["payload_name"]
        for child in self._extraction.children():
            if child.name() == name:
                return child.open()
        raise LookupError(f"no payload {name!r}")


    def recover_blocks(self) -> Iterator[Tuple[int, Union[bytes, pparse.UnsupportedFormatException]]]:
        """Decode every complete block on its own: ``(index, output)`` or ``(index, error)``."""
        for i, b in enumerate(self.blocks()):
            try:
                yield i, b.decode()
            except pparse.UnsupportedFormatException as e:
                yield i, e


    def status(self) -> Dict[str, Any]:
        streams = self.streams()
        blocks = [e for s in streams for e in s["blocks"].value]
        return {
            "format": self.root_node().value["format"],
            "streams": len(streams),
            "blocks": len(blocks),
            "layout_source": self.layout_source(),
            "index_matches": [s["index"]["matches"] if s["index"] else None for s in streams],
            "complete": self.complete and all(s["footer"] is not None for s in streams),
        }
