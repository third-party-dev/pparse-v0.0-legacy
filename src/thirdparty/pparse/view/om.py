#!/usr/bin/env python3

from __future__ import annotations

from typing import Any, Optional

import logging

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.base import View

# from thirdparty.pparse.lazy.protobuf.meta import PbImport


class Om(View):
    """Huawei OM model containers."""

    PARSER_MODULE = "thirdparty.pparse.lazy.om"
    RESULT_KEY = "om"
    DEFAULT_NAME = "unnamed.om"


    def open_fpath(
        self, fpath: str, recursion: Optional[pparse.RecursionControl] = None, header_only: bool = False
    ) -> Om:
        # header_only is accepted for compatibility; the OM parser always parses the partition table.
        return super().open_fpath(fpath, recursion=recursion)


    def from_bytesio(
        self,
        bytes_io: Any,
        recursion: Optional[pparse.RecursionControl] = None,
        header_only: bool = False,
        fname: str = "unnamed.om",
    ) -> Om:
        return super().from_bytesio(bytes_io, fname=fname, recursion=recursion)
