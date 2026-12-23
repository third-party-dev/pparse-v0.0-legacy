"""New format commands register their shared view definitions."""

import argparse
import importlib

import pytest


@pytest.mark.parametrize('name', ['acuity', 'armnn', 'caffe2', 'executorch'])
def test_format_command_registration(name):
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest='format')
    module = importlib.import_module(f'thirdparty.pparse.cli.pparse_{name}')
    getattr(module, f'register_pparse_{name}')(subparsers)
    parsed = parser.parse_args([name, 'view', 'model'])
    assert parsed.format == name
