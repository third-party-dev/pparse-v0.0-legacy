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
    from .registry import TypeRegistry


def _reader_window(reader: Reader) -> tuple:
    """Return ``(offset, length)`` of the readable window of ``reader``.

    The window starts at the reader's current position and runs to the end of
    the range (or the end of the data for an unbounded cursor).
    """
    offset = reader.tell()
    if isinstance(reader, Range):
        return offset, reader.left()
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


    # Process all data at once.
    # TODO: Parse data lazily.
    # TODO: What is the interface that only parses what we need to?
    def scan_data(self) -> Extraction:
        """Trigger all registered parsers to scan the full data source.

        Note: Legacy/Unused

        Returns:
            ``self``, to allow chaining.
        """
        for parser in self._parser.values():
            parser.scan_data()
        return self


    # extraction = Extraction.from_xml("<job />")
    @classmethod
    def from_xml(cls, xml_src: Any, pparse_xml: Any = None, **kwargs: Any) -> Extraction:
        """Load and resume ``Extraction`` from state in XML.

        Args:
            xml_src: An XML element or string describing the extraction.
            pparse_xml: The root XML resolver used to resolve references.

        Returns:
            A populated ``Extraction`` instance.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        raise NotImplementedError("from_xml not implemented")


    # extraction.to_xml() -> "<job />"
    def to_xml(self) -> str:
        """Stop and save the current state of ``Extraction`` to XML.

        Returns:
            An XML string representation of this extraction.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        raise NotImplementedError("to_xml not implemented")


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


    # extraction = Extraction.from_xml("<job />")
    @classmethod
    def from_xml(
        cls,
        xml_src: Any,
        pparse_xml: Optional[Any] = None,
        registry: Optional[TypeRegistry] = None,
        parent: Optional[Extraction] = None,
    ) -> BytesExtraction:
        """Load and resume a ``BytesExtraction`` from an XML element.

        Reads the ``<datasource />`` child element to create the underlying
        data object, wraps it in a ``Range``, and recursively processes any
        child extractions and result references.

        Args:
            xml_src: An XML element or string describing the extraction.
            pparse_xml: The parent ``PparseXml`` resolver, required when
                result references (``<result />``) are present.
            registry: The ``TypeRegistry`` used to resolve type names.
                Defaults to ``default_registry()``.
            parent: The parent extraction, for nested ``<child_extractions />``.

        Returns:
            A populated ``BytesExtraction`` with its reader set up.

        Raises:
            Exception: If required attributes or elements are missing, or if
                result references are present but no resolver is provided.
        """

        from thirdparty.pparse._xml import XmlNode

        from .data import Data
        from .registry import default_registry

        if registry is None:
            registry = default_registry()

        xml = XmlNode.as_node(xml_src)

        if not xml.has_attr("name"):
            raise Exception("extraction must have a name")
        name = xml['name']

        datasource_xml = xml.get('datasource')
        if datasource_xml is None or not datasource_xml.has_attr('type'):
            raise Exception(f"extraction {name!r} must have a <datasource type=... />")
        data_cls = registry.type(datasource_xml['type'], base=Data)
        data_source = data_cls.from_xml(datasource_xml)

        # TODO: Assuming Range for now.
        reader = Range(data_source.open(), data_source.length)

        # Note: Each <extraction> in this (stub) format names its own <datasource>,
        # so even children are Root provenance; Plan 2 adds Slice/Derived/File.
        extraction = cls(name=name, reader=reader)
        if parent is not None:
            parent.add_child(extraction)
        xml.set_obj_inst(extraction)

        # <results><result id="0" /> ...</results>
        result_refs = [r for container in xml.get_all('results') for r in container.get_all('result')]
        if result_refs and pparse_xml is None:
            raise Exception("Result references found, but missing reference resolver.")

        for result_ref in result_refs:
            if not result_ref.has_attr('id'):
                raise Exception("All result references must have id attribute.")
            pparse_xml.add_result_ref(int(result_ref['id']), extraction)

        # Recurse into child extractions
        for container in xml.get_all('child_extractions'):
            for child_xml in container.get_all('extraction'):
                if not child_xml.has_attr("type"):
                    raise Exception("extraction must have a type attribute.")
                extraction_cls = registry.type(child_xml['type'], base=Extraction)
                child = extraction_cls.from_xml(child_xml, pparse_xml, registry=registry, parent=extraction)
                child_xml.set_obj_inst(child)

        return extraction


    # extraction.to_xml() -> "<job />"
    def to_xml(self) -> str:
        raise NotImplementedError("to_xml not implemented")
