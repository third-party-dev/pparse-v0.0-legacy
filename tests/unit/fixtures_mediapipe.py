"""A MediaPipe bundle laid out like the official bundler's: stored members, zero fill so that data is aligned to 4."""

import io
import zipfile
from pathlib import Path

from fixtures_tflite import tiny_tflite

DATA = Path(__file__).resolve().parent.parent / "data" / "mediapipe"
MODEL = tiny_tflite(external=False, appended_zip=False)


def bundle(members, method=zipfile.ZIP_STORED):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", method) as archive:
        for name, data in members:
            info = zipfile.ZipInfo(name)
            info.compress_type = method
            fill = 4 - (out.tell() + 30 + len(name)) % 4
            out.write(bytes(fill))
            archive.start_dir = out.tell()
            archive.writestr(info, data)
    return out.getvalue()


BUNDLE = bundle(
    [
        ("detector.tflite", MODEL),
        ("geometry.binarypb", (DATA / "geometry.binarypb").read_bytes()),
        ("manifest.pb", (DATA / "manifest.pb").read_bytes()),
        ("landmarks.tflite", MODEL),
    ]
)
