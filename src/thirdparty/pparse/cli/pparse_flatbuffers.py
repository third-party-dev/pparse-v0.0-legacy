from __future__ import annotations

import logging

log = logging.getLogger(__name__)

from typing import Any

from thirdparty.pparse.cli.formats import register_format, run_view, view_command


def register_pparse_flatbuffers(subparsers: Any) -> None:
    register_format(subparsers, "flatbuffers")


def flatbuffers_view(args: Any) -> None:
    """`pparse flatbuffers view` (generated; see thirdparty.pparse.cli.formats)."""
    run_view(view_command("flatbuffers", "view"), args)
