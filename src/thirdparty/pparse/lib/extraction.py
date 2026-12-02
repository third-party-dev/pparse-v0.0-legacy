"""Extraction classes that couple a data source to one or more parsers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from .provenance import Provenance, Root, Slice
from .reader import (
    Range,
    Reader,
)

if TYPE_CHECKING:
    from .node import Node
    from .parser import Parser


def _reader_window(reader: Reader) -> tuple:
    """Return ``(offset, length)`` of the readable window of ``reader``.

    The window starts at the reader's current position and runs to the end of
    the range (or the end of the data for an unbounded cursor). The length is
    ``None`` when it is not known (yet).
    """
    offset = reader.tell()
    if isinstance(reader, Range):
        return offset, None if reader.is_pending() else reader.left()
    length = getattr(reader.data(), "length", None)
    return offset, (length - offset) if length is not None else None


# Generic artifact that ties parsers to cursor-ed data.
class Extraction:
    """Abstract representation of a named data source with zero or more attached parsers.

    An ``Extraction`` couples a raw data source (file, URL, in-memory buffer)
    with the parsers that know how to interpret it.  Subclasses implement
    ``open()`` to return a ``Reader`` positioned at the start of the data.

    Extractions form a tree: a parser that discovers embedded data (a zip
    entry, a JSON header, a sibling file) creates a child extraction and
    registers it with ``add_child``.  Each extraction records its
    ``provenance`` -- where its bytes come from.

    Args:
        name: A human-readable name for this extraction (e.g. a filename).
        source: The parent this ``Extraction`` was derived from, if any.
        provenance: Where the bytes come from; subclasses compute a default.
    """


    def __init__(
        self,
        name: Optional[str] = None,
        source: Optional[Extraction] = None,
        provenance: Optional[Provenance] = None,
    ) -> None:
        # The extraction we came from. Detect parser via source.
        self._source: Optional[Extraction] = source
        self._name: Optional[str] = name  # name of extraction
        self._parser: Dict[str, Any] = {}  # parsers by id
        self._result: Dict[Any, Optional[Node]] = {}  # results by parser id
        self._extractions: List[Extraction] = []  # child extractions
        self._provenance: Optional[Provenance] = provenance
        self._claimed_by: Optional[Extraction] = None  # group extraction that owns this one


    def name(self) -> Optional[str]:
        """Return the name of this extraction.

        Returns:
            The extraction name, or ``None`` if not set.
        """
        return self._name


    def set_name(self, name: str) -> Extraction:
        """Set the name of this extraction.

        Args:
            name: The new name.

        Returns:
            ``self``, to allow chaining.
        """
        self._name = name
        return self


    def source(self) -> Optional[Extraction]:
        """Return the parent extraction, or ``None`` for a root extraction."""
        return self._source


    def provenance(self) -> Optional[Provenance]:
        """Return the provenance record describing where this extraction's bytes come from."""
        return self._provenance


    def claimed_by(self) -> Optional[Extraction]:
        """Return the group extraction this extraction is an explicit member of, if any."""
        return self._claimed_by


    def set_claimed_by(self, group: Optional[Extraction]) -> None:
        """Mark this extraction as a member of ``group`` (each extraction has at most one explicit group).

        Raises:
            ValueError: If it already belongs to a different group.
        """
        if group is not None and self._claimed_by is not None and self._claimed_by is not group:
            raise ValueError(f"extraction {self.name()!r} is already claimed by {self._claimed_by.name()!r}")
        self._claimed_by = group


    def groups(self) -> List[Extraction]:
        """Return the explicit group and every group it is (transitively) a member of."""
        out: List[Extraction] = []
        group = self._claimed_by
        while group is not None and group not in out:
            out.append(group)
            group = group._claimed_by
        return out


    def children(self) -> List[Extraction]:
        """Return the child extractions discovered within this extraction."""
        return list(self._extractions)


    def add_child(self, child: Extraction) -> Extraction:
        """Register ``child`` as an extraction discovered within this one.

        Args:
            child: The child extraction. Its ``source()`` becomes ``self``.

        Returns:
            ``child``, to allow chaining.

        Raises:
            ValueError: If ``child`` already belongs to a different parent.
        """
        if child._source is not None and child._source is not self:
            raise ValueError(f"extraction {child.name()!r} already has a parent extraction")
        child._source = self
        if not any(c is child for c in self._extractions):
            self._extractions.append(child)
        return child


    def remove_child(self, child: Extraction) -> None:
        """Forget ``child`` (a stale discovery, e.g. a recovery replaced by the real parse); its source is cleared."""
        self._extractions = [c for c in self._extractions if c is not child]
        if child._source is self:
            child._source = None


    def root(self) -> Extraction:
        """Return the top-most ancestor extraction."""
        node: Extraction = self
        while node._source is not None:
            node = node._source
        return node


    # ! adding parser to an extraction is the old way of thinking. Now, we want to add a new
    # ! potential result tree.
    # At this point, caller has identified a parser for the extraction. The system now
    # needs to create a result slot that will contain the root node of the result and
    # the root node will hold the initial parser instance (which gets copied to all
    # relevant children).
    def add_result(self, id: Any, root_node: Optional[Node]) -> None:
        """Register a root node against a result slot.

        Args:
            id: The result identifier (typically a string key).
            root_node: The root ``Node`` of the parse result, or ``None`` if
                the result has not been populated yet.
        """
        self._result[id] = root_node


    def results(self) -> Dict[Any, Optional[Node]]:
        """Return the result root nodes keyed by result id."""
        return dict(self._result)


    # TODO: Create passthrough load() for result or results
    def add_parser(self, id: str, parser: Optional[Parser]) -> None:
        """Register a parser under a string identifier.

        Parsers register themselves on construction, so this is normally only
        called by ``Parser.__init__``.

        Args:
            id: A unique string key for this parser.
            parser: The ``Parser`` instance to register.

        Raises:
            ValueError: If a different parser is already registered under ``id``.
        """
        existing = self._parser.get(id)
        if existing is not None and parser is not None and existing is not parser:
            raise ValueError(f"extraction {self.name()!r} already has a different parser with id {id!r}")
        self._parser[id] = parser


    def has_parser(self, parser_id: str) -> bool:
        """Return whether a parser with the given ID has been registered.

        Args:
            parser_id: The parser identifier to check.

        Returns:
            ``True`` if a parser with that ID exists, ``False`` otherwise.
        """
        return parser_id in self._parser


    def parsers(self) -> Dict[str, Any]:
        """Return the registered parsers keyed by parser id."""
        return dict(self._parser)


    def discover_parsers(self, parser_registry: Dict[str, Any]) -> Extraction:
        """Auto-detect applicable parsers from a registry and register them.

        For each parser in ``parser_registry`` that has not already been
        registered, the method tries ``match_extension`` on the extraction
        name and then ``match_magic`` on the data bytes.  The first matching
        parser is instantiated (which registers it).

        Args:
            parser_registry: A mapping of parser ID strings to parser classes.

        Returns:
            ``self``, to allow chaining.
        """
        for pname, parser in parser_registry.items():
            if not self.has_parser(pname):
                if parser.match_extension(self.name()):
                    parser(self, pname)
                    continue
                if parser.match_magic(self.open()):
                    parser(self, pname)
                    continue

        return self


    def open(self) -> Reader:
        """Return a fresh ``Reader`` positioned at the start of the ``Extraction``'s data.

        Returns:
            A ``Reader`` ready for use at offset 0.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        raise NotImplementedError()


# Generic artifact that ties parsers to cursor-ed data.
class BytesExtraction(Extraction):
    """An ``Extraction`` backed by a ``Reader`` over a ``Data`` source.

    Used when the raw data is accessible via a ``Reader`` -- for example, a
    ``Range`` wrapping a file or a ``BytesIoData`` cursor.  Exactly one of
    ``source`` or ``reader`` must be provided:

    - ``reader``: the extraction reads through a duplicate of ``reader``.
      Without ``provenance`` it is a ``Root`` of ``reader.data()``.
    - ``source``: the extraction covers the whole of ``source``'s data, is
      registered as a child of ``source``, and gets ``Slice`` provenance.

    Args:
        name: A human-readable name for this extraction (e.g. relative filename).
        source: Parent ``Extraction`` to ``open`` a ``Reader``.
        reader: An existing ``Reader`` to use directly.
        provenance: Where the bytes come from (defaults as described above).

    Raises:
        ValueError: If both or neither of ``source`` and ``reader`` are provided.
    """


    def __init__(
        self,
        name: Optional[str] = None,
        source: Optional[Extraction] = None,
        reader: Optional[Reader] = None,
        provenance: Optional[Provenance] = None,
    ) -> None:
        super().__init__(name, None, provenance)

        if (source is None) == (reader is None):
            raise ValueError("Only one of source or data reader can be non-None.")

        if reader is not None:
            # 'self' reads through its own copy of the given reader.
            self._reader: Reader = reader.dup()
            if self._provenance is None:
                self._provenance = Root(self._reader.data())
        else:
            assert source is not None
            self._reader = source.open()
            if self._provenance is None:
                offset, length = _reader_window(self._reader)
                self._provenance = Slice(source, offset, length)
            source.add_child(self)

        # self._reader cursor is only used for dup() and tell()


    @classmethod
    def child_of(
        cls,
        parent: Any,
        name: str,
        reader: Reader,
        provenance: Optional[Provenance] = None,
    ) -> BytesExtraction:
        """Create an extraction for data discovered inside ``parent`` and link it as a child.

        Args:
            parent: The enclosing ``Extraction``, or a ``Node`` whose parser's
                extraction is the parent.
            name: The child's name (e.g. ``"data.pkl"``).
            reader: A ``Reader`` over the child's bytes.
            provenance: Where the bytes come from. Defaults to a ``Slice`` of
                the parent, which requires ``reader`` to read the parent's ``Data``.

        Returns:
            The new child ``BytesExtraction``.

        Raises:
            ValueError: If no provenance is given and ``reader`` does not read
                from the parent's ``Data``.
        """
        parent_extraction = parent if isinstance(parent, Extraction) else parent.ctx().parser().source()

        if provenance is None:
            if not isinstance(parent_extraction, BytesExtraction) or reader.data() is not parent_extraction.data():
                raise ValueError(f"child extraction {name!r} does not read its parent's data; pass explicit provenance")
            offset, length = _reader_window(reader)
            provenance = Slice(parent_extraction, offset, length)

        child = cls(name=name, reader=reader, provenance=provenance)
        parent_extraction.add_child(child)
        return child


    @classmethod
    def for_reader(
        cls,
        name: str,
        reader: Reader,
        parent: Any = None,
        provenance: Optional[Provenance] = None,
    ) -> BytesExtraction:
        """Create a root extraction, or a child of ``parent`` when one is given.

        This is the helper nested-parser factories (``from_reader`` and friends) use.

        Args:
            name: The extraction name.
            reader: A ``Reader`` over the bytes.
            parent: Optional parent ``Extraction`` or ``Node``.
            provenance: Optional explicit provenance.

        Returns:
            The new ``BytesExtraction``.
        """
        if parent is None:
            return cls(name=name, reader=reader, provenance=provenance)
        return cls.child_of(parent, name, reader, provenance=provenance)


    def open(self) -> Reader:
        """Return ``Reader`` positioned at the start of the data.

        Returns:
            A duplicated ``Reader`` at offset 0.
        """
        return self._reader.dup()


    def tell(self) -> int:
        """Return the current byte offset of the internal reader.

        Returns:
            The current read position.
        """
        return self._reader.tell()


    def data(self) -> Any:
        """Return the ``Data`` backend this extraction reads from."""
        return self._reader.data()
