"""Register the tf view command."""

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_tf(subparsers: Any) -> None:
    register_format(subparsers, "tf")
