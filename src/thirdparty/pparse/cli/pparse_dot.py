"""Register the dot view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_dot(subparsers):
    return register_format(subparsers, "dot")
