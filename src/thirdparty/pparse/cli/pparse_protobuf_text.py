from __future__ import annotations

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_protobuf_text(subparsers: Any) -> None:
    register_format(subparsers, "protobuf-text")
