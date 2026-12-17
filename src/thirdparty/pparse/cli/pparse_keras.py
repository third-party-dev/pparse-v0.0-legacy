"""Register the Keras view command."""

from __future__ import annotations

from typing import Any

from thirdparty.pparse.cli.formats import register_format, run_view, view_command


def register_pparse_keras(subparsers: Any) -> None:
    register_format(subparsers, "keras")


def keras_view(args: Any) -> None:
    """`pparse keras view` (generated; see thirdparty.pparse.cli.formats)."""
    run_view(view_command("keras", "view"), args)
