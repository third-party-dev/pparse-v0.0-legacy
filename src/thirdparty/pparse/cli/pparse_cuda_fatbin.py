"""CUDA fatbinary command."""

from thirdparty.pparse.cli.formats import register_format


def register_pparse_cuda_fatbin(subparsers):
    register_format(subparsers, "cuda-fatbin")
