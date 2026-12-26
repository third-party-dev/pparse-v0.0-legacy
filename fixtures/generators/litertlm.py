"""A LiteRT-LM bundle with a section of each kind. Needs flatc for the header."""

import json
import os
import struct
import subprocess
import tempfile
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = os.path.join(HERE, "..", "..", "tools", "bundles", "schemas", "litertlm", "schema.fbs")
BLOCK = 16 << 10


def fixture(name):
    with open(os.path.join(HERE, "..", name), "rb") as f:
        return f.read()


def field(number, x):
    x = x.encode() if isinstance(x, str) else x
    return bytes([number << 3 | 2, len(x)]) + x


def entry(key, kind, value):
    return {"key": key, "value_type": kind, "value": {"value": value}}


#: ``{"version": "1.0", …}`` as Hugging Face writes it.
TOKENIZER = json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}}).encode()
#: An LlmMetadata: a start token, and the prompt of the user.
METADATA = field(1, field(2, "<bos>")) + field(3, field(1, field(1, "<user>") + field(2, "</user>")))
WEIGHTS = bytes(range(256))


def bundle(sections, system, version=(1, 5, 0)):
    """``sections``: (type, bytes, entries), each in blocks of its own."""
    at, objects, body = BLOCK, [], b""
    for kind, data, items in sections:
        body += bytes(-len(body) % BLOCK)
        at = BLOCK + len(body)
        objects.append({"items": items, "begin_offset": at, "end_offset": at + len(data), "data_type": kind})
        body += data
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "header.json")
        with open(path, "w") as f:
            json.dump({"system_metadata": {"entries": system}, "section_metadata": {"objects": objects}}, f)
        subprocess.run(["flatc", "-o", d, "--binary", SCHEMA, path], check=True)
        with open(os.path.join(d, "header.bin"), "rb") as f:
            header = f.read()
    end = 32 + len(header)
    return b"LITERTLM" + struct.pack("<4IQ", *version, 0, end) + header + bytes(BLOCK - end) + body


def sections():
    return [
        ("TFLiteModel", fixture("tiny.tflite"), [entry("model_type", "StringValue", "tf_lite_prefill_decode"), entry("size", "Int32", -3)]),
        ("TFLiteWeights", WEIGHTS, [entry("model_type", "StringValue", "tf_lite_prefill_decode")]),
        ("SP_Tokenizer", fixture("tokenizer.model"), []),
        ("HF_Tokenizer_Zlib", struct.pack("<Q", len(TOKENIZER)) + zlib.compress(TOKENIZER), []),
        ("LlmMetadataProto", METADATA, []),
        ("GenericBinaryData", b"anything", []),
    ]


SYSTEM = [entry("Authors", "StringValue", "ppnxt"), entry("scale", "Float32", 0.5), entry("big", "UInt64", 1 << 40), entry("ok", "Bool", True), entry("small", "Int8", -1), entry("wide", "Double", 0.25)]

if __name__ == "__main__":
    data = bundle(sections(), SYSTEM)
    with open(os.path.join(HERE, "..", "sections.litertlm"), "wb") as f:
        f.write(data)
    print("sections.litertlm", len(data))
