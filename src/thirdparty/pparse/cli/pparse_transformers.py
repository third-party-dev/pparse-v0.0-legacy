"""Register the transformers view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_transformers(subparsers):
    return register_format(subparsers, "transformers")
