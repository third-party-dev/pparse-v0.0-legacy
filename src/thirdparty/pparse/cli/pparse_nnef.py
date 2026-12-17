"""Register the nnef view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_nnef(subparsers):
    return register_format(subparsers, "nnef")
