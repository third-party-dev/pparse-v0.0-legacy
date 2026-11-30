#!/usr/bin/env python3

from __future__ import annotations


import logging

log = logging.getLogger(__name__)

from thirdparty.pparse.view.base import View


class MNN(View):
    """MNN models (flatbuffers with the MNN schema)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.flatbuffers"
    RESULT_KEY = "flatbuffers"
    DEFAULT_NAME = "unnamed.mnn"


    def parser_options(self, fname: str) -> dict:
        from pathlib import Path

        return {
            "ext_list": [Path(fname).suffix],
            "pkg_namespace": "thirdparty.pparse.data",
            "relative_path": "fbs/mnn/MNN.json",
        }
