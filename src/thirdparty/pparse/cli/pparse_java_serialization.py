"""Register the Java Object Serialization view command."""

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_java_serialization(subparsers: Any) -> None:
    register_format(subparsers, "java-serialization")
