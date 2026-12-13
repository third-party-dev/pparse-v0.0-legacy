"""Codecs: the allow-listed ways bytes are derived from other bytes.

This module is the registry and the base classes. A codec is a ``Codec`` subclass that
declares its own ``name`` (and ``aliases``). It exists for pparse when an installed
distribution lists it in the entry-point group ``thirdparty.pparse.codecs``::

    [project.entry-points."thirdparty.pparse.codecs"]
    gzip = "thirdparty.pparse.codecs.deflate:GzipCodec"

The entry-point name must be the name the class declares. ``discover()`` (run when this module
is imported) loads this distribution's codecs first, then the others; a name that is already
registered is refused, so another distribution cannot replace a codec, and a codec that fails
to load is logged and skipped. pparse's own codecs are packages in the namespace
``thirdparty.pparse.codecs`` (no ``__init__.py``; one folder per codec or family), which
other distributions may also use for theirs. Entry points are the only source: a source
tree whose metadata is missing or out of date has no codecs until it is installed again
(``pip install -e .``).

A ``Codec`` turns a window of source bytes into derived bytes (inflate a zip
entry, gunzip a payload, ...). ``Derived`` provenance and ``DerivedData`` name a
codec; names read from XML only ever select codecs registered here, never code
(PLAN-checkpoints-1-codecs §2).

Names (``CODEC_NAMES``) are ``stored``, ``deflate-raw``, ``zlib``, ``gzip``,
``bzip2``, ``xz``, ``lzma-alone``, ``lz4`` (frames, pure Python), and the parametric ``7z-folder`` and ``rar-run``. ``zip-stored`` and ``zip-inflate`` are permanent aliases of
``stored`` and ``deflate-raw``, so older saved documents still load.

Every codec can decode a whole buffer (``decompress``). Codecs with
``streamable = True`` (all but ``stored``) also give a streaming decoder
(``new_decoder``) that ``DerivedData`` uses for bounded, windowed access to large
outputs and for outputs whose length is not known yet (PLAN-checkpoints-1 §5).
A decoder has zlib's ``decompressobj`` interface (``decompress(chunk,
max_length)``, ``unconsumed_tail``, ``eof``) plus ``needs_input``; it has
``copy()`` only when the codec is ``checkpointable``. For multi-member codecs
(gzip, bzip2) ``eof`` means "between members": more members may follow until
the input ends.

Errors: data that cannot be valid raises ``UnsupportedFormatException``;
data that ends too early raises ``EndOfDataException`` (more may come). A
buffer cut exactly between two members is itself a valid stream, so
``decompress`` cannot tell it was truncated; callers that know the source
length (``DerivedData``) check that they have all of it.

``resume_class`` is how the codec can resume midstream (PLAN-checkpoints §5.2):
``free``, ``small``, ``boundary`` or ``start``.
"""

from __future__ import annotations

import logging
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .exceptions import EndOfDataException, UnsupportedFormatException

CHUNK = 1 << 20  # input fed to a decoder per call, so multi-member input is not re-copied


class UnknownCodecError(ValueError):
    """Raised for a codec name that is not in the allow-list."""


def all_zero(view: memoryview) -> bool:
    """Return whether ``view`` holds only zero bytes, scanning it in bounded chunks."""
    return all(not bytes(view[i : i + CHUNK]).strip(b"\0") for i in range(0, len(view), CHUNK))


def decode_member(dec: Any, view: memoryview, start: int, what: str) -> Tuple[bytes, int]:
    """Feed ``view[start:]`` to ``dec`` in chunks until its stream ends.

    Returns:
        ``(output, end)``: the decoded bytes and the offset just past the stream.

    Raises:
        EndOfDataException: If the input ends before the stream does.
        UnsupportedFormatException: If the decoder rejects the data.
    """
    parts = []
    p = start
    try:
        while not dec.eof and p < len(view):
            chunk = view[p : p + CHUNK]
            parts.append(dec.decompress(chunk))
            p += len(chunk)
    except (zlib.error, OSError, EOFError) as e:
        raise UnsupportedFormatException(f"corrupt {what} data ({e})", offset=start) from None
    if not dec.eof:
        raise EndOfDataException(f"{what} stream ends early", offset=start)
    return b"".join(parts), p - len(dec.unused_data)


class MemberDecoder:
    """Shared parts of the multi-member streaming decoders.

    ``_head`` holds input that has been fed but not decoded yet (a partial
    member header or trailer); ``_members`` counts finished members. After at
    least one member, zero bytes where a header would start are padding, and
    only zeros may follow.
    """

    MAGIC = b""


    def __init__(self) -> None:
        self._head = b""
        self._members = 0
        self._padding = False
        self.unconsumed_tail = b""


    def _between_members(self) -> bool:
        raise NotImplementedError


    @property
    def eof(self) -> bool:
        """Whether the input so far ends exactly between members (after at least one)."""
        return self._members > 0 and self._between_members() and not self._head


    def _start_member(self, buf: bytes) -> Optional[bytes]:
        """Handle input at a member boundary: padding, or the start of the next member.

        Returns:
            ``None`` when nothing more can be done with ``buf`` yet, else ``buf``.
        """
        if not buf:
            return None
        if self._members and (self._padding or buf[0] == 0):
            if buf.strip(b"\0"):
                raise UnsupportedFormatException(f"data after {self.MAGIC!r} stream padding")
            self._padding = True
            return None
        return buf


class FramedDecoder(MemberDecoder):
    """Streaming decoder of one or more concatenated streams of a ``bz2``/``lzma`` style decompressor.

    Subclasses set ``FACTORY`` (makes a decompressor), ``ERRORS`` (its corrupt-data exceptions)
    and ``NAME``. No ``copy()``: these engines cannot be duplicated.
    """

    FACTORY: Any = None
    ERRORS: Tuple[type, ...] = ()
    NAME = ""
    SKIP_ZEROS = False  # zero padding between streams (xz), instead of only after the last one


    def __init__(self) -> None:
        super().__init__()
        self._dec: Any = None


    def _between_members(self) -> bool:
        return self._dec is None


    @property
    def needs_input(self) -> bool:
        return not self.unconsumed_tail and (self._dec is None or self._dec.needs_input)


    def _start_member(self, buf: bytes) -> Optional[bytes]:
        if not self.SKIP_ZEROS:
            return super()._start_member(buf)
        if self._members:
            buf = buf.lstrip(b"\0")
        return buf or None


    def decompress(self, data: bytes, max_length: int = 0) -> bytes:
        out = []
        produced = 0
        data = bytes(data)
        self.unconsumed_tail = b""
        while True:
            if self._dec is None:
                buf = self._start_member(self._head + data)
                self._head = data = b""
                if buf is None:
                    break
                self._dec = self.FACTORY()
                data = buf
            limit = max_length - produced if max_length else -1
            if max_length and limit <= 0:
                self.unconsumed_tail = data
                break
            try:
                chunk = self._dec.decompress(data, limit)
            except self.ERRORS as e:
                raise UnsupportedFormatException(f"corrupt {self.NAME} data ({e})") from None
            out.append(chunk)
            produced += len(chunk)
            if not self._dec.eof:
                break
            data = self._dec.unused_data
            self._dec = None
            self._members += 1
            if not self.MULTI:
                break
        return b"".join(out)


    MULTI = True


class Codec:
    """Base class of codecs.

    Attributes:
        name: Canonical name.
        aliases: Other accepted names.
        resume_class: ``free``, ``small``, ``boundary`` or ``start``.
        streamable: Whether ``new_decoder`` is supported.
        checkpointable: Whether its decoders support ``copy()`` (in-session
            midstream checkpoints).
        multi_member: Whether a stream may continue after its decoder reports
            ``eof`` (concatenated members), so only the end of input ends it.
    """

    name = ""
    aliases: Tuple[str, ...] = ()
    resume_class = "start"
    streamable = False
    checkpointable = False
    multi_member = False
    parametric = False  # needs parameters (``DerivedData.params``): ``new_decoder(params)``, ``decompress(raw, params)``


    def decompress(self, raw: bytes) -> bytes:
        """Return the derived bytes of the complete source ``raw``."""
        raise NotImplementedError


    def new_decoder(self) -> Any:
        """Return a streaming decoder (see the module docstring)."""
        raise UnsupportedFormatException(f"codec {self.name!r} has no streaming decoder")


def decode_whole(dec: Any, raw: bytes, what: str) -> bytes:
    """Decode a complete buffer with a streaming decoder; a stream that does not end is truncated."""
    if not len(raw):
        raise EndOfDataException(f"Not enough data to parse {what} header", offset=0)
    out = dec.decompress(bytes(raw))
    if not dec.eof:
        raise EndOfDataException(f"{what} stream ends early")
    return out

log = logging.getLogger(__name__)

# Entry-point group in which a distribution declares its codecs: ``<codec name> = "<module>:<Codec class>"``.
GROUP = "thirdparty.pparse.codecs"
DISTRIBUTION = "thirdparty-pparse"
_CODECS: Dict[str, Codec] = {}
_SOURCES: Dict[str, str] = {}  # codec name -> the distribution that declared it
_ORDER: List[str] = []  # canonical names and aliases, in registration order
_PENDING: List[Tuple[str, str, str]] = []  # (entry-point name, "module:Class", distribution) still to load, in order


def register(cls: Any, source: str = "", declared: Optional[str] = None) -> bool:
    """Add a codec class to the allow-list under the name it declares (``cls.name``) and its aliases.

    Refused (logged, ``False``): not a ``Codec`` subclass with a name; a name that is already
    taken (the first one stays); ``declared`` (the entry-point name) different from ``cls.name``.
    """
    if not (isinstance(cls, type) and issubclass(cls, Codec) and cls.name):
        log.warning("codec from %s: %r is not a Codec class with a name", source, cls)
        return False
    if declared is not None and declared != cls.name:
        log.warning("codec from %s: entry point %r names a codec that calls itself %r; ignored", source, declared, cls.name)
        return False
    names = (cls.name, *cls.aliases)
    taken = [n for n in names if n in _CODECS]
    if taken:
        log.warning("codec from %s: name %s is already registered by %s; ignored", source, taken, _SOURCES.get(taken[0]))
        return False
    instance = cls()
    for name in names:
        _CODECS[name] = instance
        _SOURCES[name] = source
        _ORDER.append(name)
    return True


def _load(name: str, target: str, source: str) -> bool:
    """Import one declared codec and register it. ``False`` when its module is still being imported (try again later)."""
    import importlib

    module_name, _, attr = target.partition(":")
    try:
        module = importlib.import_module(module_name)
        if not hasattr(module, attr) and getattr(getattr(module, "__spec__", None), "_initializing", False):
            # The module is what started this import (it imports this one): it registers on first use.
            return False
        cls = getattr(module, attr)
    except Exception as e:  # a plug-in that cannot be loaded must not take the others down
        if source == DISTRIBUTION:
            raise
        log.warning("codec %s from %s cannot be loaded (%s: %s)", name, source, type(e).__name__, e)
        return True
    register(cls, source, declared=name)
    return True


def _settle() -> None:
    """Load what is declared and not loaded yet, strictly in order (so a plug-in never registers a name before a built-in)."""
    while _PENDING and _load(*_PENDING[0]):
        del _PENDING[0]


def _normal(name: Any) -> str:
    return str(name or "").lower().replace("_", "-").replace(".", "-")


def declared() -> List[Tuple[str, str, str]]:
    """``(codec name, "module:Class", distribution)`` of every entry point in ``GROUP``.

    This distribution's codecs come first, in the order its metadata lists them, then the
    others by distribution and name. Without installed metadata there are none.
    """
    from importlib import metadata

    found = metadata.entry_points()
    points = list(found.select(group=GROUP)) if hasattr(found, "select") else list(found.get(GROUP, ()))  # type: ignore[attr-defined]
    own: List[Tuple[str, str, str]] = []
    other: List[Tuple[str, str, str]] = []
    for point in points:
        dist = _normal(getattr(getattr(point, "dist", None), "name", ""))
        (own if dist == DISTRIBUTION else other).append((point.name, point.value, dist or "?"))
    if not own:
        log.warning(
            "no codecs are declared by %s: its metadata is missing or out of date (install it, e.g. pip install -e .)",
            DISTRIBUTION,
        )
    return own + sorted(set(other), key=lambda item: (item[2], item[0]))


def discover() -> None:
    """Register every codec declared through the ``thirdparty.pparse.codecs`` entry-point group.

    What exists is what installed distributions declare, never anything read from input.
    """
    _PENDING[:] = declared()
    _settle()


class _Names(Sequence):  # type: ignore[type-arg]
    """A live view of the registered names, in registration order (this distribution's codecs first)."""


    def __init__(self, aliases: bool) -> None:
        self._aliases = aliases


    def _names(self) -> Tuple[str, ...]:
        _settle()
        return tuple(n for n in _ORDER if self._aliases or _CODECS[n].name == n)


    def __getitem__(self, index: Any) -> Any:
        return self._names()[index]


    def __len__(self) -> int:
        return len(self._names())


    def __contains__(self, name: object) -> bool:
        _settle()
        return name in _CODECS and (self._aliases or _CODECS[name].name == name)  # type: ignore[index]


    def __eq__(self, other: object) -> bool:
        return self._names() == tuple(other) if isinstance(other, (tuple, list, _Names)) else NotImplemented


    def __hash__(self) -> int:
        return hash(self._names())


    def __repr__(self) -> str:
        return repr(self._names())


discover()
CODEC_NAMES = _Names(aliases=False)
ALL_NAMES = _Names(aliases=True)


def codec(name: str) -> Codec:
    """Return the codec called ``name`` (canonical or alias).

    Raises:
        UnknownCodecError: If ``name`` is not in the allow-list.
    """
    if _PENDING:
        _settle()
    found: Optional[Codec] = _CODECS.get(name)
    if found is None:
        hint = "" if _CODECS else " (no codecs are registered: is thirdparty-pparse installed? try pip install -e .)"
        raise UnknownCodecError(f"Unknown codec {name!r}; expected one of {ALL_NAMES}{hint}")
    return found
