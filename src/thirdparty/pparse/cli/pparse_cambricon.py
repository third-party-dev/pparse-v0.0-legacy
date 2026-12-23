"""Register the cambricon view command."""

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_cambricon(subparsers: Any) -> None:
    register_format(subparsers, "cambricon")
