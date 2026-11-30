#!/usr/bin/env python3

from __future__ import annotations


import logging

log = logging.getLogger(__name__)

from thirdparty.pparse.view.base import View


class Pickle(View):
    """Python pickles (safe, non-executing interpretation)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.pickle"
    RESULT_KEY = "pkl"
    DEFAULT_NAME = "unnamed.pkl"
