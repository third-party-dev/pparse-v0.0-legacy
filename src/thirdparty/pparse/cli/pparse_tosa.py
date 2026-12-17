"""Register the TOSA view command."""

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_tosa(subparsers: Any) -> None:
    register_format(subparsers, "tosa")
