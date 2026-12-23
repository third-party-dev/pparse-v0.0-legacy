"""Register the espresso view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_espresso(subparsers):
    return register_format(subparsers, "espresso")
