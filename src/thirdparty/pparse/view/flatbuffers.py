#!/usr/bin/env python3

from __future__ import annotations

from typing import Any, Optional

import logging

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.base import View


class Flatbuffers(View):
    """Any flatbuffer, given its schema (flatc --json reflection output)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.flatbuffers"
    RESULT_KEY = "flatbuffers"
    DEFAULT_NAME = "unnamed.flatbuffers.bin"


    def __init__(self, extraction: Optional[pparse.BytesExtraction] = None, tolerant: bool = True) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self._json_schema_path: Optional[str] = None


    def parser_options(self, fname: str) -> dict:
        from pathlib import Path

        return {"ext_list": [Path(fname).suffix], "json_schema_path": str(self._json_schema_path)}


    def open_fpath(
        self, fpath: str, json_schema_path: str, recursion: Optional[pparse.RecursionControl] = None
    ) -> Flatbuffers:
        self._json_schema_path = json_schema_path
        return super().open_fpath(fpath, recursion=recursion)


    def from_bytesio(
        self,
        bytes_io: Any,
        json_schema_path: str,
        fname: str = "unnamed.flatbuffers.bin",
        recursion: Optional[pparse.RecursionControl] = None,
    ) -> Flatbuffers:
        self._json_schema_path = json_schema_path
        return super().from_bytesio(bytes_io, fname=fname, recursion=recursion)
