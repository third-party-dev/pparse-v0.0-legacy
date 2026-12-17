"""Register the RKNN view command."""

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_rknn(subparsers: Any) -> None:
    register_format(subparsers, "rknn")
