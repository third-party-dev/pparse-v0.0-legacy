"""Register the tnn view command."""

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_tnn(subparsers: Any) -> None:
    register_format(subparsers, "tnn")
