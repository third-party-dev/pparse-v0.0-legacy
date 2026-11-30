"""ONNX schema helpers.

Not a parser package: ONNX files are parsed by the protobuf parser
(``thirdparty.pparse.lazy.protobuf`` with the ``onnx.pb`` schema, see
``thirdparty.pparse.view.onnx``). ``meta.py`` holds ONNX-specific constants
(e.g. ``OnnxDataType``) used by the ONNX view.
"""
