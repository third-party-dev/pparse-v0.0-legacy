"""Register the Caffe2 view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_caffe2(subparsers):
    return register_format(subparsers, 'caffe2')
