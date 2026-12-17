"""Register the NNabla view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_nnabla(subparsers):
    register_format(subparsers, "nnabla")
