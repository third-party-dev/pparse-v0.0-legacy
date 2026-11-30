#!/usr/bin/env python3

from __future__ import annotations


import logging

log = logging.getLogger(__name__)

from thirdparty.pparse.view.base import View


class Zip(View):
    """Zip archives."""

    PARSER_MODULE = "thirdparty.pparse.lazy.zip"
    RESULT_KEY = "zip"
    DEFAULT_NAME = "unnamed.zip"
