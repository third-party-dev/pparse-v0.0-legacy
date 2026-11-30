#!/usr/bin/env python3

from __future__ import annotations

from typing import Any, Optional

import logging

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.base import View


class Parser(View):
    """Any protobuf message, given a compiled schema (FileDescriptorSet) and message type."""

    PARSER_MODULE = "thirdparty.pparse.lazy.protobuf"
    RESULT_KEY = "protobuf"
    DEFAULT_NAME = "unnamed.protobuf.bin"


    def __init__(self, extraction: Optional[pparse.BytesExtraction] = None, tolerant: bool = True) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self._pbpath: Any = None
        self._msgtype: str = ""


    def parser_options(self, fname: str) -> dict:
        from pathlib import Path

        return {"ext_list": [Path(fname).suffix], "init_msgtype": self._msgtype, "pb_path": str(self._pbpath)}


    def open_fpath(
        self, fpath: str, pbpath: Any, msgtype: str, recursion: Optional[pparse.RecursionControl] = None
    ) -> Parser:
        self._pbpath, self._msgtype = pbpath, msgtype
        return super().open_fpath(fpath, recursion=recursion)


    def from_bytesio(
        self,
        bytes_io: Any,
        pbpath: Any,
        msgtype: str,
        fname: str = "unnamed.protobuf.bin",
        recursion: Optional[pparse.RecursionControl] = None,
    ) -> Parser:
        self._pbpath, self._msgtype = pbpath, msgtype
        return super().from_bytesio(bytes_io, fname=fname, recursion=recursion)
