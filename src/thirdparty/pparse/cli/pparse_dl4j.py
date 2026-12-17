"""Register the DL4J view command."""

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_dl4j(subparsers: Any) -> None:
    register_format(subparsers, "dl4j")
