"""Register the onednn view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_onednn(subparsers):
    return register_format(subparsers, "onednn")
