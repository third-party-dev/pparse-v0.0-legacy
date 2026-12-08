from __future__ import annotations

import logging

log = logging.getLogger(__name__)

from typing import Any

from thirdparty.pparse.cli.formats import register_format, run_view, view_command


def register_pparse_hdf5(subparsers: Any) -> None:
    register_format(subparsers, "hdf5")


def hdf5_view(args: Any) -> None:
    """`pparse hdf5 view` (generated; see thirdparty.pparse.cli.formats)."""
    run_view(view_command("hdf5", "view"), args)
