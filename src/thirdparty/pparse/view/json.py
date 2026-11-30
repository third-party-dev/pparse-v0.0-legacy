#!/usr/bin/env python3

from __future__ import annotations


import logging

log = logging.getLogger(__name__)

from thirdparty.pparse.view.base import View


class Json(View):
    """JSON documents."""

    PARSER_MODULE = "thirdparty.pparse.lazy.json"
    RESULT_KEY = "json"
    DEFAULT_NAME = "unnamed.json"
