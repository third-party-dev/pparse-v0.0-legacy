"""Register the Caffe view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_caffe(subparsers):
    return register_format(subparsers, 'caffe')
