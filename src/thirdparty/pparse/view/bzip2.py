"""View of bzip2 files: streams, blocks (found by scanning), per-block decode/verify, recovery."""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterator, List, Tuple, Union

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.bzip2 import meta
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View

log = logging.getLogger(__name__)


class Block:
    """One bzip2 block: decode it alone, verify its CRC, find its place in the output."""


    def __init__(self, view: Bzip2, stream: Dict[str, Any], entry: Dict[str, Any]) -> None:
        self._view, self._stream, self.entry = view, stream, entry


    def decode(self) -> bytes:
        """The block's output. Raises ``UnsupportedFormatException`` if it is corrupt, ``EndOfDataException`` if cut."""
        e = self.entry
        if e["bit_length"] is None:
            raise pparse.EndOfDataException(f"bzip2 block {e['index']} is not complete yet")
        data, _start, _size = source_window(self._view._extraction)
        first = e["bit_offset"] // 8
        window = bytes(data.open(first).peek((e["bit_offset"] + e["bit_length"] + 7) // 8 - first))
        shift = e["bit_offset"] - first * 8
        return meta.decode_block(window, self._stream["level"], shift, shift + e["bit_length"])


    def verify(self) -> bool:
        """Whether the block decodes and both CRCs match (the single-block stream checks them)."""
        try:
            self.decode()
        except pparse.UnsupportedFormatException:
            return False
        return True


    def out_range(self) -> Tuple[int, int]:
        """``(out_offset, out_length)`` in the payload; decodes the earlier blocks once to learn it."""
        self._view._learn_offsets()
        return self.entry["out_offset"], self.entry["out_length"]


class Bzip2(View):
    """bzip2 files (``.bz2``, ``.tbz2``, concatenated streams)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.bzip2"
    RESULT_KEY = "bzip2"
    DEFAULT_NAME = "unnamed.bz2"


    def streams(self) -> List[Dict[str, Any]]:
        """Every stream's value, walking the chain of streams (this scans all blocks)."""
        out: List[Dict[str, Any]] = []
        node = self.root_node().value["streams"][0]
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
        """All blocks of all streams, in order."""
        return [Block(self, s, e) for s in self.streams() for e in s["blocks"].value]


    def block(self, i: int) -> Block:
        return self.blocks()[i]


    def _learn_offsets(self) -> None:
        pos = 0
        for b in self.blocks():
            e = b.entry
            if e["out_offset"] is None:
                try:
                    e["out_length"] = len(b.decode())
                except (pparse.UnsupportedFormatException, pparse.EndOfDataException):
                    e["status"] = "corrupt" if e["bit_length"] is not None else "partial"
                    break
                e["out_offset"] = pos
            pos = e["out_offset"] + e["out_length"]


    def payload(self) -> pparse.Reader:
        """A ``Reader`` over the decoded payload (an open-ended range)."""
        name = self.root_node().value["payload_name"]
        for child in self._extraction.children():
            if child.name() == name:
                return child.open()
        raise LookupError(f"no payload {name!r}")


    def recover_blocks(self) -> Iterator[Tuple[int, Union[bytes, pparse.UnsupportedFormatException]]]:
        """Decode every complete block on its own: ``(index, output)`` or ``(index, error)`` (like bzip2recover)."""
        for i, b in enumerate(self.blocks()):
            if b.entry["bit_length"] is None:
                continue
            try:
                yield i, b.decode()
            except pparse.UnsupportedFormatException as e:
                yield i, e


    def status(self) -> Dict[str, Any]:
        streams = self.streams()
        blocks = [e for s in streams for e in s["blocks"].value]
        return {
            "streams": len(streams),
            "blocks": len(blocks),
            "partial": sum(1 for e in blocks if e["status"] == "partial"),
            "eos": [s["eos"] is not None for s in streams],
            "complete": self.complete and all(s["eos"] is not None for s in streams),
        }
