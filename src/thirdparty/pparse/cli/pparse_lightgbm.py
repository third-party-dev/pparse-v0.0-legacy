"""Register the lightgbm view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_lightgbm(subparsers):
    return register_format(subparsers, "lightgbm")
