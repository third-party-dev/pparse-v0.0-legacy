"""Register the qnn view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_qnn(subparsers):
    return register_format(subparsers, "qnn")
