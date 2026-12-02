"""View of gzip files: members (walked lazily), the decompressed payload, status."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.base import View

log = logging.getLogger(__name__)


class Gzip(View):
    """gzip files (``.gz``, ``.tgz``, BGZF)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.gzip"
    RESULT_KEY = "gzip"
    DEFAULT_NAME = "unnamed.gz"


    def members(self, limit: int = 0) -> List[Dict[str, Any]]:
        """Walk the member chain and return each member's value (``limit`` > 0: at most that many).

        Finding a member's end decompresses it (except BGZF). A file that ends inside
        a member stops the walk; the error is recorded in ``errors``.
        """
        out: List[Dict[str, Any]] = []
        node = self.root_node().value["members"][0]
        while node is not None and (not limit or len(out) < limit):
            value = node.value
            out.append(value)
            try:
                value["next"].load()
            except pparse.EndOfDataException as e:
                self._record(e)
                break
            node = value["next"].value["member"]
        return out


    def trailing(self) -> Dict[str, Any]:
        """``{"bytes", "kind"}`` after the last member (``None`` values until the chain is walked)."""
        last = self.members()[-1]
        nxt = last["next"].value
        return {"bytes": nxt["trailing_bytes"], "kind": nxt["trailing_kind"]}


    def payload(self) -> pparse.Reader:
        """A ``Reader`` over the decompressed payload (an open-ended range)."""
        name = self.root_node().value["payload_name"]
        for child in self._extraction.children():
            if child.name() == name:
                return child.open()
        raise LookupError(f"no payload {name!r}")


    def status(self) -> Dict[str, Any]:
        """Members found, bytes available and CRC results."""
        found = self.members()
        return {
            "members": len(found),
            "bgzf": self.root_node().value["bgzf"],
            "crc_ok": [m["crc_ok"] for m in found],
            "complete": self.complete,
            "available": self._extraction.data().length,
        }
