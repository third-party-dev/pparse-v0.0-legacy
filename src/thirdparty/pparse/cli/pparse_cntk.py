"""Register the cntk view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_cntk(subparsers):
    return register_format(subparsers, "cntk")
