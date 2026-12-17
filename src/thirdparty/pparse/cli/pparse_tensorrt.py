"""Register the TensorRT plan view command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_tensorrt(subparsers):
    register_format(subparsers, "tensorrt")
