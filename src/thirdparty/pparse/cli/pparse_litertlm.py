"""Register the LiteRT-LM view command."""

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_litertlm(subparsers: Any) -> None:
    register_format(subparsers, "litertlm")
