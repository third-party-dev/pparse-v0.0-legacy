"""Register the Weka model view command."""

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_weka(subparsers: Any) -> None:
    register_format(subparsers, "weka")
