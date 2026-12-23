"""Register the coreml view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_coreml(subparsers):
    return register_format(subparsers, "coreml")
