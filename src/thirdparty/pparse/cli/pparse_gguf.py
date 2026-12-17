"""Register the GGUF view command."""

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_gguf(subparsers: Any) -> None:
    register_format(subparsers, "gguf")
