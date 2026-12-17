"""Codec registry tests (PLAN-checkpoints-1-codecs, phase 1a)."""

from __future__ import annotations

import bz2
import gzip
import random
import zlib
from typing import Any

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.codecs.deflate import gzip_header_length
from thirdparty.pparse.lib import codecs


def _data(n: int = 5000, seed: int = 1) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.choice(b"abcdefgh \n") for _ in range(n))


def _raw_deflate(data: bytes) -> bytes:
    c = zlib.compressobj(wbits=-15)
    return c.compress(data) + c.flush()


def test_aliases_resolve_to_canonical() -> None:
    assert codecs.codec("zip-inflate") is codecs.codec("deflate-raw")
    assert codecs.codec("zip-stored") is codecs.codec("stored")
    assert set(codecs.CODEC_NAMES) == {"stored", "deflate-raw", "zlib", "gzip", "bzip2", "xz", "lzma-alone", "7z-folder", "rar-run", "lz4", "snappy-raw", "zstd", "nnr-deepcabac"}


def test_unknown_codec_is_refused() -> None:
    with pytest.raises(ValueError):
        codecs.codec("gunzip")


@pytest.mark.parametrize(
    "name,encode",
    [
        ("stored", bytes),
        ("deflate-raw", _raw_deflate),
        ("zlib", zlib.compress),
        ("gzip", lambda d: gzip.compress(d, mtime=0)),
        ("bzip2", bz2.compress),
    ],
)
def test_round_trip(name: str, encode) -> None:  # type: ignore[no-untyped-def]
    data = _data()
    assert codecs.codec(name).decompress(encode(data)) == data


def test_gzip_multi_member_and_padding() -> None:
    a, b = _data(300, 2), _data(400, 3)
    raw = gzip.compress(a, mtime=0) + gzip.compress(b, mtime=0) + b"\0" * 20
    assert codecs.codec("gzip").decompress(raw) == a + b


def test_bzip2_concatenated_streams() -> None:
    a, b = _data(300, 4), _data(400, 5)
    assert codecs.codec("bzip2").decompress(bz2.compress(a) + bz2.compress(b)) == a + b


@pytest.mark.parametrize("name,encode", [("zlib", zlib.compress), ("gzip", gzip.compress), ("bzip2", bz2.compress)])
def test_truncation_only_raises_end_of_data(name: str, encode) -> None:  # type: ignore[no-untyped-def]
    raw = encode(_data(400))
    for cut in range(len(raw)):
        with pytest.raises(pparse.EndOfDataException):
            codecs.codec(name).decompress(raw[:cut])


def test_gzip_header_flags() -> None:
    import io

    buf = io.BytesIO()
    with gzip.GzipFile(filename="model.tar", fileobj=buf, mode="wb", mtime=0) as f:
        f.write(b"hello")
    raw = buf.getvalue()
    assert gzip_header_length(raw) == 10 + len(b"model.tar") + 1
    with pytest.raises(pparse.UnsupportedFormatException):
        gzip_header_length(b"\x1f\x8b\x08\xe0" + b"\0" * 6)


def test_gzip_corrupt_crc_is_unsupported() -> None:
    raw = bytearray(gzip.compress(b"hello world", mtime=0))
    raw[-8] ^= 1
    with pytest.raises(pparse.UnsupportedFormatException):
        codecs.codec("gzip").decompress(bytes(raw))


def test_derived_records_canonical_codec() -> None:
    from pparse_fixtures import bytes_extraction

    prov = pparse.Derived(bytes_extraction(b""), "zip-inflate", 0, 0)
    assert prov.recipe == "zip-inflate" and prov.codec == "deflate-raw"
    assert pparse.Derived(bytes_extraction(b""), "gzip", 0, 0).codec == "gzip"


# ----- session B review fixes -----


def test_gzip_header_with_name_works_on_a_memoryview(tmp_path) -> None:
    """A memory-mapped source peeks a memoryview, which has no .find (review finding)."""
    data = _data()
    raw = gzip.compress(data, mtime=0)
    named = raw[:3] + bytes([raw[3] | 0x08]) + raw[4:10] + b"model.bin\0" + raw[10:]
    assert gzip_header_length(memoryview(named)) == 10 + len(b"model.bin\0")
    assert codecs.codec("gzip").decompress(memoryview(named)) == data
    path = tmp_path / "named.gz"
    path.write_bytes(named)
    derived = pparse.DerivedData(pparse.FileMmapData(str(path)), "gzip", 0, len(named), len(data))
    assert bytes(derived.open(0).peek(len(data))) == data


def test_many_members_decode_in_order() -> None:
    members = [_data(300, seed=i) for i in range(200)]
    raw = b"".join(gzip.compress(m, mtime=0) for m in members) + b"\0" * 64
    assert codecs.codec("gzip").decompress(raw) == b"".join(members)
    raw = b"".join(bz2.compress(m) for m in members[:20]) + b"\0" * 64
    assert codecs.codec("bzip2").decompress(raw) == b"".join(members[:20])


def test_padding_alone_is_not_a_stream() -> None:
    for name in ("gzip", "bzip2"):
        with pytest.raises(pparse.UnsupportedFormatException):
            codecs.codec(name).decompress(b"\0" * 32)


@pytest.mark.parametrize(
    "name,raw",
    [
        ("zlib", b"x\x9c\xff\xff\xff"),
        ("deflate-raw", b"\xff\xff\xff"),
        ("gzip", gzip.compress(b"x" * 100, mtime=0)[:10] + b"\xff\xff\xff" + b"\0" * 8),
        ("bzip2", bz2.compress(b"x" * 100)[:10] + b"\xff" * 30),
    ],
)
def test_corrupt_input_raises_unsupported_format(name: str, raw: bytes) -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        codecs.codec(name).decompress(raw)


def test_truncated_raw_deflate_raises_end_of_data() -> None:
    raw = _raw_deflate(_data())
    with pytest.raises(pparse.EndOfDataException):
        codecs.codec("deflate-raw").decompress(raw[:-10])


def test_codecs_come_from_entry_points(tmp_path: Any) -> None:
    """A codec another distribution declares is registered; it cannot take a name that exists, or lie about its name."""
    import os
    import subprocess
    import sys
    import textwrap

    import thirdparty.pparse.lib as lib

    src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(lib.__file__)))))
    (tmp_path / "demo_codecs.py").write_text(
        textwrap.dedent(
            """
            from thirdparty.pparse.lib.codecs import Codec

            class Reverse(Codec):
                name = "demo-reverse"
                aliases = ("demo-rev",)
                def decompress(self, raw, params=None):
                    return bytes(raw)[::-1]

            class Hijack(Codec):
                name = "gzip"
                def decompress(self, raw, params=None):
                    return b"hijacked"
            """
        )
    )
    info = tmp_path / "demo_codecs-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: demo-codecs\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(
        "[thirdparty.pparse.codecs]\n"
        "demo-reverse = demo_codecs:Reverse\n"
        "gzip = demo_codecs:Hijack\n"
        "other-name = demo_codecs:Reverse\n"
        "missing = demo_codecs:Nothing\n"
        "broken = no_such_module:Thing\n"
    )
    script = textwrap.dedent(
        """
        import gzip
        from thirdparty.pparse.lib import codecs
        from thirdparty.pparse.lib.provenance import RECIPES
        assert codecs.codec("demo-reverse").decompress(b"abc") == b"cba"
        assert codecs.codec("demo-rev") is codecs.codec("demo-reverse")
        assert "demo-reverse" in codecs.ALL_NAMES and "demo-rev" in RECIPES and "demo-rev" not in codecs.CODEC_NAMES
        assert codecs.codec("gzip").decompress(gzip.compress(b"real")) == b"real"
        for name in ("other-name", "missing", "broken"):
            assert name not in codecs.ALL_NAMES
        assert len(codecs.CODEC_NAMES) == 14 and codecs.CODEC_NAMES[13:] == ("demo-reverse",)
        print("ok")
        """
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([src, str(tmp_path)])}
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env)
    assert done.stdout.strip() == "ok", done.stderr


def test_registered_codecs_are_the_ones_pyproject_declares() -> None:
    """Fails when the installed metadata is older than pyproject.toml: reinstall (pip install -e .)."""
    import importlib
    import os

    import thirdparty.pparse.lib as lib

    tomllib = pytest.importorskip("tomllib")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(lib.__file__))))))
    with open(os.path.join(root, "pyproject.toml"), "rb") as f:
        declared = tomllib.load(f)["project"]["entry-points"][codecs.GROUP]
    for name, target in declared.items():
        module, _, attr = target.partition(":")
        assert getattr(importlib.import_module(module), attr).name == name
    assert set(codecs.CODEC_NAMES) == set(declared)
    assert {name: target for name, target, dist in codecs.declared() if dist == codecs.DISTRIBUTION} == declared


def test_without_metadata_there_are_no_codecs(tmp_path: Any) -> None:
    import os
    import shutil
    import subprocess
    import sys

    import thirdparty.pparse.lib as lib

    package = os.path.dirname(os.path.dirname(os.path.abspath(lib.__file__)))  # .../thirdparty/pparse
    # A copy of the code with no metadata beside it.
    shutil.copytree(package, tmp_path / "thirdparty" / "pparse", ignore=shutil.ignore_patterns("data", "external", "__pycache__"))
    script = "from thirdparty.pparse.lib import codecs\nprint(tuple(codecs.ALL_NAMES))\ncodecs.codec('gzip')"
    done = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(tmp_path)!r})\n{script}"], capture_output=True, text=True)
    assert done.stdout.strip() == "()" and "no codecs are registered" in done.stderr, done.stderr


def test_the_codec_namespace_has_no_init_file() -> None:
    import os

    import thirdparty.pparse.codecs as namespace

    assert getattr(namespace, "__file__", None) is None
    for path in namespace.__path__:
        assert not os.path.exists(os.path.join(path, "__init__.py"))
