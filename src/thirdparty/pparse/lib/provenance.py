"""Provenance records describing where an ``Extraction``'s bytes come from.

Every ``Extraction`` carries exactly one provenance object.  Provenance is the
information needed to rebuild the extraction's ``Data``/``Reader`` without
re-running the parser that discovered it:

- ``Root`` - the user supplied a ``Data`` object directly (file, URL, buffer).
- ``Slice`` - the bytes are a window of the parent extraction's ``Data``.
- ``Derived`` - the bytes are computed from a window of the parent's ``Data``
  (e.g. a zip entry that must be inflated).
- ``File`` - a parser opened a separate file (e.g. a safetensors shard listed
  by a safetensors index).

Provenance objects are deliberately simple: they hold scalars plus a
reference to the parent ``Extraction`` (or a ``Data`` for roots).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Optional

if TYPE_CHECKING:
    from .extraction import Extraction


# Recipes understood by ``Derived`` provenance.
RECIPE_ZIP_INFLATE = "zip-inflate"
RECIPE_ZIP_STORED = "zip-stored"

# Recipes are codec names (``lib/codecs.py``); the zip names are permanent aliases.
from .codecs import ALL_NAMES as RECIPES  # noqa: E402
from .codecs import codec as get_codec  # noqa: E402


class Provenance:
    """Base class for all provenance kinds.

    Attributes:
        kind: Stable string name of the provenance kind (used by XML export).
    """

    kind: str = "unknown"


    def parent(self) -> Optional[Extraction]:
        """Return the extraction this provenance derives from, if any.

        Returns:
            The parent ``Extraction``, or ``None`` for root provenance.
        """
        return None


    def __repr__(self) -> str:
        fields = ", ".join(f"{k}={v!r}" for k, v in vars(self).items() if k != "_parent")
        return f"{type(self).__name__}({fields})"


class Root(Provenance):
    """Bytes come straight from a user-supplied ``Data`` object.

    Args:
        data: The ``Data`` backend (``FileData``, ``HttpCachedData``, ...).
    """

    kind = "root"


    def __init__(self, data: Any) -> None:
        self.data = data


class Slice(Provenance):
    """Bytes are the window ``[offset, offset + length)`` of the parent's ``Data``.

    Offsets are absolute within the parent's ``Data`` (which the child shares).

    Args:
        parent: The parent ``Extraction``.
        offset: Absolute start offset of the window.
        length: Number of bytes in the window.
    """

    kind = "slice"


    def __init__(self, parent: Extraction, offset: int, length: int) -> None:
        self._parent = parent
        self.offset = offset
        self.length = length


    def parent(self) -> Optional[Extraction]:
        return self._parent


class Derived(Provenance):
    """Bytes are computed by applying ``recipe`` to a window of the parent's ``Data``.

    Args:
        parent: The parent ``Extraction`` that holds the source bytes.
        recipe: One of ``RECIPES`` (e.g. ``"zip-inflate"``).
        offset: Absolute start offset of the source window in the parent's ``Data``.
        length: Number of source bytes (e.g. compressed size), or ``None`` for "to the end of
            the parent's data" (the parent's own length was pending when this was made).
        crc32: Optional CRC32 of the derived bytes, used to verify a rebuild.

    Raises:
        ValueError: If ``recipe`` is not a known recipe.
    """

    kind = "derived"


    def __init__(
        self, parent: Extraction, recipe: str, offset: int, length: Optional[int], crc32: Optional[int] = None
    ) -> None:
        if recipe not in RECIPES:
            raise ValueError(f"Unknown derived recipe {recipe!r}; expected one of {RECIPES}")
        self.codec = get_codec(recipe).name
        self._parent = parent
        self.recipe = recipe
        self.offset = offset
        self.length = length
        self.crc32 = crc32


    def parent(self) -> Optional[Extraction]:
        return self._parent


class Spliced(Provenance):
    """Bytes are pieces of the parent's ``Data`` (and zero holes), concatenated.

    The pieces live on the extraction's ``SplicedData`` (they may grow while a
    parse runs); this provenance records only where they point.

    Args:
        parent: The extraction whose ``Data`` the pieces point into.
    """

    kind = "spliced"


    def __init__(self, parent: Optional[Extraction]) -> None:
        self._parent = parent


    def parent(self) -> Optional[Extraction]:
        return self._parent


class File(Provenance):
    """Bytes come from a separate file that a parser discovered and opened.

    Args:
        path: The path the parser opened.
        relative_to: The extraction whose file ``path`` was resolved against
            (e.g. the safetensors index), if any.
    """

    kind = "file"


    def __init__(self, path: str, relative_to: Optional[Extraction] = None) -> None:
        self.path = path
        self._parent = relative_to


    def parent(self) -> Optional[Extraction]:
        return self._parent


class DirectoryProvenance(Provenance):
    """A directory on the local file system (no bytes of its own).

    Args:
        path: The directory path.
    """

    kind = "directory"


    def __init__(self, path: str) -> None:
        self.path = path


class Group(Provenance):
    """Several extractions that form one unit (PLAN-scanner §7).

    The group's bytes are its anchor's bytes; the other members are referenced
    by role.

    Args:
        anchor: The anchor extraction (e.g. the index or metadata file).
        members: ``{role: extraction}`` of the companions (files or other groups).
    """

    kind = "group"


    def __init__(self, anchor: Extraction, members: Mapping[str, Extraction]) -> None:
        self.anchor = anchor
        self.members = dict(members)


    def __repr__(self) -> str:
        names = {role: m.name() for role, m in self.members.items()}
        return f"Group(anchor={self.anchor.name()!r}, members={names!r})"


def apply_recipe(recipe: str, raw: bytes) -> bytes:
    """Compute derived bytes from the source window ``raw``.

    Args:
        recipe: One of ``RECIPES``.
        raw: The source bytes (e.g. a zip entry's compressed data).

    Returns:
        The derived bytes.

    Raises:
        ValueError: If ``recipe`` is unknown.
    """
    return get_codec(recipe).decompress(raw)
