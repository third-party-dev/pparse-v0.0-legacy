"""Register the ExecuTorch view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_executorch(subparsers):
    return register_format(subparsers, 'executorch')
