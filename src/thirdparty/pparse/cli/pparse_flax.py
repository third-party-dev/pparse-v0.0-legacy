"""Register the flax view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_flax(subparsers):
    return register_format(subparsers, "flax")
