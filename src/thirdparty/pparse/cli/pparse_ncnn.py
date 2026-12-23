"""Register the ncnn view commands."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_ncnn(subparsers):
    return register_format(subparsers, "ncnn")
