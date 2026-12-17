"""Register the JAX Export view command."""

from typing import Any

from thirdparty.pparse.cli.formats import register_format


def register_pparse_jax_export(subparsers: Any) -> None:
    register_format(subparsers, "jax-export")
